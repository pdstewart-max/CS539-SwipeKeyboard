"""
    `swipe demo`: a QWERTY panel to swipe on with the mouse or trackpad (Tkinter, from the standard library).

    The keys are drawn from the training layout (the dataset's qwerty.json: centres and half-sizes in the
    normalized frame). A drag is recorded as (x / canvas width, y / canvas height, milliseconds), the frame the
    dataset's touches are in, and decoded by SwipePipeline: the training resampling to 64 points at 60 Hz, the
    encoder, the decoder if one is trained, the trie beam search, and the LM given the sentence so far. The resampled
    points the encoder saw are drawn over the trace. Clicking a candidate (or pressing 1-9) appends it to the sentence,
    which becomes the context of the next swipe. Above the keys, the LM's next-word suggestions for that context are
    shown before each swipe; clicking one appends it without swiping.

    "Swipe a sentence" demonstrates the context: type a sentence and each word is swiped out in turn with mouse
    events, decoded with the words before it as context, and the intended word appended. With some sloppiness (each
    letter aimed off its key centre, as a hurried finger does) the swipe alone is ambiguous; the report compares what
    the swipe alone (α = 1) would put first with what S(w) puts first, word by word.

    The panel's aspect ratio is the median canvas of swipe-1's training split (`swipe demo --measure-aspect`), so key
    shapes match what the model saw. A mouse is not a finger: speeds and the absence of touch jitter differ from the
    recorded swipes, so decoding can be worse than the test accuracy suggests.

        swipe demo                              the window
        swipe demo --sentence "..."             the window, with the sentence ready to swipe out
        swipe demo --self-test                  open it, swipe --word along its keys, check candidates, pick one, close
        swipe demo --self-test --sentence "..." open it, swipe the sentence out, check the report, close
        swipe demo --dry-run                    no window: decode the ideal swipe of --word and print the candidates
        swipe demo --dry-run --sentence "..."   no window: swipe the sentence out and print the report
"""
import math
import queue
import random
import threading
import time
from dataclasses import dataclass, field

from ..data.layout import qwerty

SURFACE, INK, INK_2, KEY, KEY_EDGE = "#ffffff", "#191919", "#666666", "#f2f2f2", "#c2c2c2"
TRACE, RESAMPLED, ACCENT = "#257de0", "#f47230", "#257de0"
GOOD, BAD, TARGET_TOP, TARGET_LOW = "#1a7f37", "#cf222e", "#dcf3e3", "#fff2cc"
KEY_RADII = (0.05, 0.1667)   # half-width, half-height of a key when the layout has none

BOTH_RIGHT, FIXED, BROKEN, BOTH_WRONG = "both right", "fixed by context", "broken by context", "both wrong"


# ------------------------------------------------------------------------------------------------ swipes
def ideal_swipe(word, layout=None, aspect=2.383, hz=60, speed=1.5, start=1_700_000_000_000, sloppiness=0.0, rng=None):
    """
        A synthetic swipe of word: straight segments through its letters' key centres (repeated letters collapse),
        sampled at hz with a constant speed (canvas widths per second, in physical units), as dataset points.
        sloppiness > 0 aims each letter off its key centre by N(0, sloppiness) key widths and heights, as a hurried
        finger does; rng (a random.Random) makes it repeatable.
    """
    layout = layout or qwerty()
    letters = [c for i, c in enumerate(word.lower()) if c in layout.char_to_idx and (i == 0 or c != word.lower()[i - 1])]
    if not letters:
        raise ValueError(f"{word!r} has no key on this layout")

    centres = [layout.keys[layout.char_to_idx[c] - 1].tolist() for c in letters]
    if sloppiness > 0:
        rng = rng or random.Random()
        aimed = []
        for c, (x, y) in zip(letters, centres):
            i = layout.char_to_idx[c] - 1
            rx, ry = layout.radii[i].tolist() if layout.radii is not None else KEY_RADII
            aimed.append([min(max(x + rng.gauss(0, sloppiness) * 2 * rx, 0.0), 1.0),
                          min(max(y + rng.gauss(0, sloppiness) * 2 * ry, 0.0), 1.0)])
        centres = aimed
    if len(centres) == 1:
        centres = [centres[0], [centres[0][0] + 0.004, centres[0][1]]]  # a tap: a tiny movement, as on a phone

    points, t = [], 0.0
    step = 1000.0 / hz
    for (x0, y0), (x1, y1) in zip(centres, centres[1:]):
        length = math.hypot((x1 - x0) * aspect, y1 - y0) / aspect   # physical, in canvas widths
        frames = max(2, round(length / speed * hz))
        for f in range(frames):
            s = f / frames
            points.append({"x": x0 + (x1 - x0) * s, "y": y0 + (y1 - y0) * s, "t": start + round(t)})
            t += step
    points.append({"x": centres[-1][0], "y": centres[-1][1], "t": start + round(t)})

    return points


def measure_aspect(config):
    """The median canvas_width / canvas_height over swipe-1's training split (configs/demo.toml's aspect)."""
    import numpy as np

    from ..data.dataset import load_splits

    train = load_splits(config, names=("train",))["train"].select_columns(["canvas_width", "canvas_height"])
    ratio = np.asarray(train["canvas_width"], dtype=float) / np.asarray(train["canvas_height"], dtype=float)
    median = float(np.median(ratio))

    print(f"median canvas aspect (width / height) over {len(ratio):,} training swipes: {median:.3f} "
          f"(5th-95th percentile {np.percentile(ratio, 5):.3f}-{np.percentile(ratio, 95):.3f})")
    print(f"configs/demo.toml [window] aspect is {config['demo']['window']['aspect']}")

    return median


def format_candidates(decoded):
    lines = [f"{'':>3} {'word':<16} {'S(w)':>8} {'log P_swipe':>12} {'log P_LM':>10} {'swipe #':>8}"]
    for i, c in enumerate(decoded.candidates, 1):
        lm = "-" if math.isnan(c.lm_logp) else f"{c.lm_logp:.3f}"
        lines.append(f"{i:>3} {c.display:<16} {c.combined:>8.3f} {c.swipe_logp:>12.3f} {lm:>10} {c.swipe_rank:>8}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- sentences
def lexicon_form(word):
    """The swipe lexicon's form of a word: lower-case a-z ("Don't" -> "dont")."""
    return "".join(c for c in word.lower() if "a" <= c <= "z")


def sentence_words(sentence):
    """(as typed, lexicon form) for each word of sentence, with surrounding punctuation dropped."""
    words = []
    for token in sentence.split():
        token = token.strip(".,;:!?\"()[]")
        if lexicon_form(token):
            words.append((token, lexicon_form(token)))
    return words


def sentence_plan(sentence, layout, aspect, sloppiness=0.0, seed=0):
    """[(as typed, lexicon form, points)]: one swipe per word, the sloppiness drawn from one seeded generator."""
    rng = random.Random(seed)
    return [(word, target, ideal_swipe(target, layout, aspect, sloppiness=sloppiness, rng=rng))
            for word, target in sentence_words(sentence)]


@dataclass
class Judged:
    """One swiped word of a sentence: what the swipe alone and the swipe with its context make of it."""
    word: str                   # as typed
    target: str                 # lexicon form
    context: str                # the words before it
    swipe_top: str              # what log P_swipe alone (α = 1) puts first ("" if nothing was found)
    context_top: str            # what S(w) puts first
    swipe_rank: int | None      # the target's rank by log P_swipe alone; None if the beam missed it
    context_rank: int | None    # the target's rank by S(w)
    predicted: list = field(default_factory=list)  # the LM's next-word suggestions for context, before the swipe

    @property
    def effect(self):
        return {(True, True): BOTH_RIGHT, (False, True): FIXED, (True, False): BROKEN,
                (False, False): BOTH_WRONG}[(self.swipe_rank == 1, self.context_rank == 1)]

    @property
    def predicted_hit(self):
        """Whether the LM suggested the word before it was swiped."""
        return self.target in {lexicon_form(w) for w in self.predicted}


def judge(word, target, decoded, predicted=()):
    beam = decoded.beam or decoded.candidates
    swipe_best = min(beam, key=lambda c: c.swipe_rank, default=None)
    return Judged(word, target, decoded.context,
                  swipe_top=swipe_best.display if swipe_best else "",
                  context_top=beam[0].display if beam else "",
                  swipe_rank=next((c.swipe_rank for c in beam if c.word == target), None),
                  context_rank=next((i for i, c in enumerate(beam, 1) if c.word == target), None),
                  predicted=list(predicted))


# LM: ✓ if the word was among the LM's suggestions before it was swiped; rank: the word's rank by the swipe alone →
# with the context
REPORT_HEADER = f"{'':>2}  {'word':<10}{'LM':<4}{'swipe alone':<12}{'with context':<14}{'rank':<7}effect"


def format_judged(i, j):
    rank = f"{j.swipe_rank or '-'}→{j.context_rank or '-'}"
    guessed = "✓" if j.predicted_hit else ("·" if j.predicted else "-")
    return (f"{i:>2}  {j.word[:9]:<10}{guessed:<4}{(j.swipe_top or '-')[:11]:<12}{(j.context_top or '-')[:13]:<14}"
            f"{rank:<7}{j.effect}")


def summarize(judged, alpha):
    n = len(judged)
    swipe, context = sum(j.swipe_rank == 1 for j in judged), sum(j.context_rank == 1 for j in judged)
    fixed, broken = sum(j.effect == FIXED for j in judged), sum(j.effect == BROKEN for j in judged)
    guessed = sum(j.predicted_hit for j in judged)
    line = (f"top-1 over {n} words: swipe alone {swipe}/{n}, with context {context}/{n}  ·  "
            f"context fixed {fixed}, broke {broken}  ·  α = {alpha:.2f}")
    if any(j.predicted for j in judged):
        line += f"  ·  LM guessed {guessed}/{n} before the swipe"
    return line


def load_pipeline(config, use_lm=True, verbose=True):
    """The pipeline, warmed up: the first decode on a GPU compiles its kernels (~10 s on MPS), the next take ~0.1 s."""
    from ..pipeline.pipeline import SwipePipeline

    pipeline = SwipePipeline.load(config, use_lm=use_lm, verbose=verbose)
    pipeline.decode(ideal_swipe("the", pipeline.layout), context="")

    return pipeline


def headless(config, word="hello", context="", use_lm=True):
    """`swipe demo --dry-run`: no window; decode the ideal swipe of word and print the candidates."""
    pipeline = load_pipeline(config, use_lm=use_lm)
    points = ideal_swipe(word, pipeline.layout, config["demo"]["window"]["aspect"])

    started = time.time()
    decoded = pipeline.decode(points, context=context, top_k=config["demo"]["decode"]["top_k"])
    print(f"ideal swipe of {word!r} ({len(points)} points at 60 Hz), context {context!r}: "
          f"{(time.time() - started) * 1000:.0f} ms")
    print(format_candidates(decoded))

    return decoded


def headless_sentence(config, use_lm=True, pipeline=None):
    """
        `swipe demo --dry-run --sentence ...`: no window; swipe each word of demo.sentence.text out with the words
        before it as context, print each word's candidates and the report, and return [Judged].
    """
    pipeline = pipeline or load_pipeline(config, use_lm=use_lm)
    settings = config["demo"]["sentence"]
    plan = sentence_plan(settings["text"], pipeline.layout, config["demo"]["window"]["aspect"],
                         float(settings["sloppiness"]), int(settings["seed"]))
    if not plan:
        raise ValueError(f"no words to swipe in {settings['text']!r}")

    print(f"swiping {' '.join(w for w, _, _ in plan)!r}: sloppiness {settings['sloppiness']}, seed {settings['seed']}")
    judged, typed = [], []
    for word, target, points in plan:
        context = " ".join(typed)
        predicted = pipeline.predict_next(context, int(settings["suggestions"]))
        decoded = pipeline.decode(points, context=context, top_k=config["demo"]["decode"]["top_k"])
        judged.append(judge(word, target, decoded, predicted))

        print(f"\n{word!r} after {context!r}" + (f"  (LM suggested: {', '.join(predicted)})" if predicted else ""))
        print(format_candidates(decoded))
        typed.append(word)

    print("\n" + REPORT_HEADER)
    for i, j in enumerate(judged, 1):
        print(format_judged(i, j))
    print(summarize(judged, pipeline.alpha))

    return judged


# ---------------------------------------------------------------------------------------------------- window
class Demo:
    def __init__(self, root, config, use_lm=True):
        import tkinter as tk
        from tkinter import font

        self.tk, self.root, self.config = tk, root, config
        window = config["demo"]["window"]
        self.width = int(window["width"])
        self.height = round(self.width / float(window["aspect"]))
        self.top_k = int(config["demo"]["decode"]["top_k"])
        sentence = config["demo"]["sentence"]
        self.n_suggestions = int(sentence["suggestions"])
        self.pause_ms = int(sentence["pause_ms"])
        self.layout = qwerty()

        self.pipeline = None
        self.words = []                      # the sentence so far: the context of the next swipe
        self.points = []
        self.trace = None
        self.decoded = None
        self.busy = False
        self.results = queue.Queue()
        self.model_lock = threading.Lock()   # decoding and suggesting share the models: one at a time
        self.suggested = (None, [])          # (context, the LM's next words after it)
        self.playing = None                  # "Swipe a sentence" in progress: {"plan", "i"}
        self.judged = []                     # its report so far

        root.title("Swipe keyboard")
        root.configure(bg=SURFACE)
        root.resizable(False, False)
        self.fonts = {"text": font.Font(family="Helvetica", size=14), "key": font.Font(family="Helvetica", size=16),
                      "word": font.Font(family="Helvetica", size=14, weight="bold"),
                      "small": font.Font(family="Helvetica", size=11), "mono": font.Font(family="Menlo", size=11)}

        top = tk.Frame(root, bg=SURFACE, padx=14, pady=10)
        top.pack(fill="x")
        self.sentence = tk.Label(top, text="", anchor="w", bg=SURFACE, fg=INK, font=self.fonts["text"])
        self.sentence.pack(side="left", fill="x", expand=True)
        for label, command in (("Clear", self.clear), ("Backspace", self.backspace)):
            tk.Button(top, text=label, command=command, font=self.fonts["small"]).pack(side="right", padx=(6, 0))

        self.strip = tk.Frame(root, bg=SURFACE, padx=14, height=34)   # the LM's next-word suggestions
        self.strip.pack(fill="x")
        self.strip.pack_propagate(False)
        self.chips = []

        self.canvas = tk.Canvas(root, width=self.width, height=self.height, bg=SURFACE, highlightthickness=0)
        self.canvas.pack(padx=14)
        self.draw_keys()
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        panel = tk.Frame(root, bg=SURFACE, padx=14, pady=8)
        panel.pack(fill="x")
        tk.Label(panel, text="Swipe a sentence:", bg=SURFACE, fg=INK, font=self.fonts["small"]).pack(side="left")
        self.entry = tk.Entry(panel, font=self.fonts["text"], width=34)
        self.entry.insert(0, sentence["text"])
        self.entry.bind("<Return>", lambda _: self.play())
        self.entry.pack(side="left", padx=(6, 10), fill="x", expand=True)
        tk.Label(panel, text="sloppiness", bg=SURFACE, fg=INK_2, font=self.fonts["small"]).pack(side="left")
        self.sloppiness = tk.DoubleVar(value=float(sentence["sloppiness"]))
        tk.Scale(panel, variable=self.sloppiness, from_=0.0, to=0.6, resolution=0.05, orient="horizontal", length=100,
                 bg=SURFACE, highlightthickness=0, font=self.fonts["small"]).pack(side="left")
        tk.Label(panel, text="seed", bg=SURFACE, fg=INK_2, font=self.fonts["small"]).pack(side="left", padx=(6, 0))
        self.seed = tk.StringVar(value=str(sentence["seed"]))
        tk.Spinbox(panel, from_=0, to=9999, textvariable=self.seed, width=4, font=self.fonts["small"]).pack(side="left")
        self.play_button = tk.Button(panel, text="Swipe it", command=self.play, font=self.fonts["small"])
        self.play_button.pack(side="left", padx=(8, 0))
        tk.Button(panel, text="Stop", command=self.stop, font=self.fonts["small"]).pack(side="left", padx=(4, 0))

        bottom = tk.Frame(root, bg=SURFACE, padx=14)
        bottom.pack(fill="x")
        self.list = tk.Frame(bottom, bg=SURFACE)           # this swipe's candidates
        self.list.pack(side="left", anchor="n")
        self.rows = []
        self.report = tk.Frame(bottom, bg=SURFACE)         # the sentence's word-by-word report
        self.report.pack(side="right", anchor="n")
        self.report_rows = []

        self.status = tk.Label(root, text="loading the models…", anchor="w", justify="left", bg=SURFACE, fg=INK_2,
                               font=self.fonts["small"], padx=14, pady=8)
        self.status.pack(fill="x")

        root.bind("<BackSpace>", self.shortcut(self.backspace))
        root.bind("<Escape>", self.shortcut(self.clear))
        for i in range(1, 10):
            root.bind(str(i), self.shortcut(lambda i=i: self.choose(i - 1)))

        self.update_sentence()
        threading.Thread(target=self._load, args=(use_lm,), daemon=True).start()
        root.after(50, self.poll)

    def shortcut(self, action):
        """A window-wide key binding that leaves typing in the sentence and seed fields alone."""
        def handler(event):
            if not isinstance(event.widget, (self.tk.Entry, self.tk.Spinbox)):
                action()
        return handler

    # ------------------------------------------------------------------------------------------- drawing
    def to_canvas(self, x, y):
        return x * self.width, y * self.height

    def draw_keys(self):
        radii = self.layout.radii
        for i, letter in enumerate(self.layout.letters):
            cx, cy = self.layout.keys[i].tolist()
            rx, ry = radii[i].tolist() if radii is not None else KEY_RADII
            x0, y0 = self.to_canvas(cx - rx, cy - ry)
            x1, y1 = self.to_canvas(cx + rx, cy + ry)
            self.canvas.create_rectangle(x0 + 3, y0 + 3, x1 - 3, y1 - 3, fill=KEY, outline=KEY_EDGE, width=1)
            self.canvas.create_text(*self.to_canvas(cx, cy), text=letter.upper(), fill=INK, font=self.fonts["key"])

    def update_sentence(self):
        text = " ".join(self.words)
        self.sentence.configure(text=text + " ▏" if text else "swipe a word…", fg=INK if text else INK_2)

    def set_status(self, extra=""):
        if self.pipeline is None:
            return
        s = self.pipeline.status
        lines = [f"encoder: {s['encoder']}", f"decoder: {s['decoder']}", f"LM: {s['lm']}  ·  {s['alpha']}"]
        if extra:
            lines.append(extra)
        self.status.configure(text="\n".join(lines))

    def draw_chips(self, target=None):
        """The LM's next-word suggestions for the sentence so far; the word about to be swiped is highlighted."""
        tk = self.tk
        for chip in self.chips:
            chip.destroy()
        self.chips = []
        if self.pipeline is None:
            return

        context, words = self.suggested
        if self.pipeline.lm is None:
            text = "no LM: no next-word suggestions"
        else:
            text = "LM expects next:" if context == " ".join(self.words) else "LM expects next: …"
        head = tk.Label(self.strip, text=text, bg=SURFACE, fg=INK_2, font=self.fonts["small"])
        head.pack(side="left")
        self.chips.append(head)

        if context != " ".join(self.words):
            return
        for word in words:
            hit = target is not None and lexicon_form(word) == target
            chip = tk.Label(self.strip, text=word, bg=ACCENT if hit else KEY, fg=SURFACE if hit else INK, padx=10,
                            pady=2, cursor="hand2", font=self.fonts["text"])
            chip.bind("<Button-1>", lambda _, word=word: self.accept(word))
            chip.pack(side="left", padx=(6, 0), pady=4)
            self.chips.append(chip)

    def clear_rows(self):
        for row in self.rows:
            row.destroy()
        self.rows = []

    def clear_report(self):
        for row in self.report_rows:
            row.destroy()
        self.report_rows = []

    # ------------------------------------------------------------------------------------------- input
    def taking_input(self):
        """The mouse draws only when the models are loaded, nothing is decoding and no sentence is being swiped out."""
        return not self.busy and self.pipeline is not None and self.playing is None

    def press(self, event):
        if self.taking_input():
            self.start_trace()
            self.move(event)

    def move(self, event):
        if self.taking_input():
            self.add_point({"x": event.x / self.width, "y": event.y / self.height, "t": round(time.monotonic() * 1000)})

    def release(self, event):
        if self.taking_input():
            self.move(event)
            self.submit(list(self.points))

    def start_trace(self):
        self.canvas.delete("swipe")
        self.points = []
        self.trace = None

    def add_point(self, point):
        self.points.append(point)
        coords = [c for p in self.points for c in self.to_canvas(p["x"], p["y"])]
        if len(coords) >= 4:
            if self.trace is None:
                self.trace = self.canvas.create_line(*coords, fill=TRACE, width=3, capstyle="round",
                                                     joinstyle="round", tags="swipe")
            else:
                self.canvas.coords(self.trace, *coords)

    def submit(self, points):
        """Decode a finished swipe off the UI thread, with the sentence so far as its context."""
        if len(points) < 2:
            return
        self.busy = True
        self.status.configure(text="decoding…")
        threading.Thread(target=self._decode, args=(points, " ".join(self.words)), daemon=True).start()

    # -------------------------------------------------------------------------------- work off the UI thread
    def _load(self, use_lm):
        try:
            self.results.put(("loaded", load_pipeline(self.config, use_lm=use_lm)))
        except Exception as error:  # shown in the window
            self.results.put(("error", f"could not load the models: {type(error).__name__}: {error}"))

    def _decode(self, points, context):
        try:
            started = time.time()
            with self.model_lock:
                decoded = self.pipeline.decode(points, context=context, top_k=self.top_k)
            self.results.put(("decoded", (decoded, len(points), time.time() - started)))
        except Exception as error:
            self.results.put(("error", f"{type(error).__name__}: {error}"))

    def _suggest(self, context):
        try:
            with self.model_lock:
                words = self.pipeline.predict_next(context, self.n_suggestions)
            self.results.put(("suggested", (context, words)))
        except Exception as error:
            self.results.put(("suggested", (context, [])))
            self.results.put(("note", f"no suggestions: {type(error).__name__}: {error}"))

    def suggest(self):
        """Ask the LM for the next words after the sentence so far; they replace the strip when they arrive."""
        if self.pipeline is None:
            return
        context = " ".join(self.words)
        if self.pipeline.lm is None:
            self.suggested = (context, [])
        else:
            threading.Thread(target=self._suggest, args=(context,), daemon=True).start()
        self.draw_chips()

    def poll(self):
        while not self.results.empty():
            kind, value = self.results.get()
            if kind == "loaded":
                self.pipeline = value
                self.set_status("ready: swipe across the keys, or swipe a sentence out below")
                self.suggest()
            elif kind == "decoded":
                self.show(*value)
            elif kind == "suggested":
                if value[0] == " ".join(self.words):
                    self.suggested = value
                    self.draw_chips(self.current_target())
            elif kind == "note":
                self.set_status(value)
            else:
                self.busy = False
                self.stop()
                self.status.configure(text=value)
        self.root.after(30, self.poll)

    # ------------------------------------------------------------------------------------------- results
    def show(self, decoded, n_points, seconds):
        self.busy = False
        self.decoded = decoded
        target = self.current_target()

        for x, y in decoded.trajectory.T.tolist():  # what the encoder saw: 64 points at 60 Hz
            cx, cy = self.to_canvas(x, y)
            self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill=RESAMPLED, outline=SURFACE, tags="swipe")

        self.clear_rows()
        header = self.tk.Label(self.list, text=f"{'':>2}  {'word':<14}{'S(w)':>8}{'log P_swipe':>12}{'log P_LM':>10}"
                                               f"{'swipe #':>9}",
                               anchor="w", bg=SURFACE, fg=INK_2, font=self.fonts["mono"])
        header.pack(fill="x")
        self.rows.append(header)

        for i, c in enumerate(decoded.candidates):
            lm = "      -" if math.isnan(c.lm_logp) else f"{c.lm_logp:>10.2f}"
            moved = "↑" if c.swipe_rank > i + 1 else ("↓" if c.swipe_rank < i + 1 else " ")
            text = f"{i + 1:>2}  {c.display[:13]:<14}{c.combined:>8.2f}{c.swipe_logp:>12.2f}{lm}{c.swipe_rank:>8} {moved}"
            background = SURFACE if c.word != target else (TARGET_TOP if i == 0 else TARGET_LOW)
            row = self.tk.Label(self.list, text=text, anchor="w", bg=background, fg=INK, cursor="hand2",
                                font=self.fonts["mono"])
            row.bind("<Button-1>", lambda _, i=i: self.choose(i))
            row.pack(fill="x")
            self.rows.append(row)

        if not decoded.candidates:
            self.rows.append(self.tk.Label(self.list, text="no word found", bg=SURFACE, fg=INK_2))
            self.rows[-1].pack(fill="x")

        context = f"context {decoded.context!r}" if decoded.context else "start of a sentence"
        self.set_status(f"{n_points} points -> 64 resampled (orange)  ·  {context}  ·  {seconds * 1000:.0f} ms  ·  "
                        f"swipe #: rank by the swipe alone (↑ the context moved it up)")

        if self.playing is not None:
            self.record(decoded)

    def append(self, word):
        """Extend the sentence: the word becomes part of the next swipe's context."""
        self.words.append(word)
        self.decoded = None
        self.canvas.delete("swipe")
        self.clear_rows()
        self.update_sentence()
        self.suggest()

    def choose(self, index):
        if self.busy or self.playing is not None or self.decoded is None or index >= len(self.decoded.candidates):
            return
        self.append(self.decoded.candidates[index].display)
        self.set_status("next word: swipe again, or click a suggestion")

    def accept(self, word):
        """A suggestion clicked: appended without swiping."""
        if self.busy or self.playing is not None:
            return
        self.append(word)
        self.set_status(f"{word!r} from the suggestions: swipe the next word")

    def backspace(self):
        if self.busy:
            return
        self.stop()
        if self.words:
            self.words.pop()
        self.update_sentence()
        self.suggest()

    def clear(self):
        if self.busy:
            return
        self.stop()
        self.words = []
        self.decoded = None
        self.canvas.delete("swipe")
        self.clear_rows()
        self.update_sentence()
        self.suggest()

    # -------------------------------------------------------------------------------- swipe a sentence
    def current_target(self):
        """The lexicon form of the word being swiped out, or None outside "Swipe a sentence"."""
        if self.playing is None or self.playing["i"] >= len(self.playing["plan"]):
            return None
        return self.playing["plan"][self.playing["i"]][1]

    def play(self):
        """Swipe the typed sentence out word by word, each decoded with the words before it as context."""
        if self.pipeline is None or self.busy or self.playing is not None:
            return
        try:
            seed = int(self.seed.get())
        except ValueError:
            seed = 0
        plan = sentence_plan(self.entry.get(), self.layout, self.width / self.height, float(self.sloppiness.get()),
                             seed)
        if not plan:
            return self.set_status("type a sentence to swipe out first")

        self.clear()
        self.clear_report()
        self.judged = []
        self.report_rows.append(self.tk.Label(self.report, text=REPORT_HEADER, anchor="w", bg=SURFACE, fg=INK_2,
                                              font=self.fonts["mono"]))
        self.report_rows[-1].pack(fill="x")
        self.summary = self.tk.Label(self.report, text="", anchor="w", justify="left", bg=SURFACE, fg=INK,
                                     font=self.fonts["small"], wraplength=480)
        self.report_rows.append(self.summary)

        self.playing = {"plan": plan, "i": 0}
        self.play_button.configure(state="disabled")
        self.root.after(self.pause_ms // 2, self.play_next)

    def play_next(self):
        p = self.playing
        if p is None:
            return
        if p["i"] == len(p["plan"]):
            return self.finish()
        if self.suggested[0] != " ".join(self.words):   # let the LM's suggestions for this context show first
            return self.root.after(50, self.play_next)

        word, target, points = p["plan"][p["i"]]
        self.draw_chips(target)
        self.set_status(f"swiping {word!r} ({p['i'] + 1} of {len(p['plan'])})")
        self.root.after(self.pause_ms // 2, self.animate, points)

    def animate(self, points, i=0):
        """
            Draw a planned swipe at its own pace, then decode exactly its points (with their 60 Hz timestamps). Not
            replayed as mouse events, so a pointer moving over the window cannot mix into it.
        """
        if self.playing is None:
            return
        if i == 0:
            self.start_trace()
        self.add_point(points[i])
        if i + 1 < len(points):
            delay = max(1, points[i + 1]["t"] - points[i]["t"])
            return self.root.after(delay, self.animate, points, i + 1)
        self.submit(list(points))

    def record(self, decoded):
        """This word's line of the report; the intended word is appended (as a user would correct to it)."""
        p = self.playing
        word, target, _ = p["plan"][p["i"]]
        predicted = self.suggested[1] if self.suggested[0] == decoded.context else []
        judged = judge(word, target, decoded, predicted)
        self.judged.append(judged)

        colour = {FIXED: GOOD, BROKEN: BAD, BOTH_WRONG: INK}.get(judged.effect, INK_2)
        row = self.tk.Label(self.report, text=format_judged(len(self.judged), judged), anchor="w", bg=SURFACE,
                            fg=colour, font=self.fonts["mono"])
        row.pack(fill="x")
        self.report_rows.append(row)

        p["i"] += 1
        self.root.after(self.pause_ms, self.play_append, word)

    def play_append(self, word):
        if self.playing is None:
            return
        self.append(word)
        self.play_next()

    def finish(self, stopped=False):
        self.playing = None
        self.play_button.configure(state="normal")
        if self.judged:
            self.summary.configure(text=summarize(self.judged, self.pipeline.alpha) + ("  (stopped)" if stopped else ""))
            self.summary.pack(fill="x", pady=(4, 0))
        self.draw_chips()
        self.set_status("sentence stopped" if stopped else
                        "sentence done: green rows are words the context fixed, red ones words it broke  ·  "
                        "LM ✓: suggested before the swipe  ·  rank: swipe alone → with context")

    def stop(self):
        if self.playing is not None:
            self.finish(stopped=True)

    # ------------------------------------------------------------------------------------------- self-test
    def inject(self, word, done):
        """Swipe word along its keys with real mouse events, one every 16 ms, then call done()."""
        points = ideal_swipe(word, self.layout, self.width / self.height)
        events = [("<ButtonPress-1>", points[0])] + [("<B1-Motion>", p) for p in points[1:-1]] + \
                 [("<ButtonRelease-1>", points[-1])]

        def send(i):
            if i == len(events):
                return done()
            name, p = events[i]
            x, y = self.to_canvas(p["x"], p["y"])
            self.canvas.event_generate(name, x=round(x), y=round(y), warp=False)
            self.root.after(16, send, i + 1)

        send(0)


def launch(config, self_test=False, word="hello", sentence=None, use_lm=True, timeout=180):
    """
        The window. sentence: put it in the "Swipe a sentence" field; with self_test, swipe it out and check the
        report instead of swiping word.
    """
    import tkinter as tk

    root = tk.Tk()
    if sentence is not None:
        config["demo"]["sentence"]["text"] = sentence
    demo = Demo(root, config, use_lm=use_lm)
    outcome = {"ok": None, "message": ""}

    if self_test:
        started = time.time()

        def fail(message):
            outcome.update(ok=False, message=message)
            root.destroy()

        def wait_for(condition, then, what):
            if condition():
                return then()
            if time.time() - started > timeout:
                return fail(f"timed out waiting for {what}")
            root.after(100, wait_for, condition, then, what)

        def after_load():
            if demo.pipeline is None:
                return fail(demo.status.cget("text"))
            if sentence is not None:
                demo.play()
                return wait_for(lambda: demo.playing is None, check_sentence, "the sentence")
            # the release starts decoding (busy) at once; it ends with candidates shown or an error in the status
            demo.inject(word, lambda: wait_for(lambda: not demo.busy, check, "candidates"))

        def check():
            decoded = demo.decoded
            if decoded is None or not decoded.candidates:
                return fail(f"no candidates: {demo.status.cget('text')}")
            words = [c.word for c in decoded.candidates]
            print(f"swiped {word!r} with {len(demo.points)} mouse events; candidates: {', '.join(words)}")
            print(format_candidates(decoded))
            demo.choose(0)
            if demo.words != [decoded.candidates[0].display]:
                return fail(f"choosing a candidate did not extend the sentence: {demo.words}")
            print(f"sentence after choosing: {' '.join(demo.words)!r}")
            outcome.update(ok=True, message=f"{word!r} in the top {len(words)}: {word in words}")
            root.after(300, root.destroy)

        def check_sentence():
            expected = [w for w, _ in sentence_words(sentence)]
            if len(demo.judged) != len(expected) or demo.words != expected:
                return fail(f"the sentence was not swiped out: {demo.words} (status: {demo.status.cget('text')})")
            print(REPORT_HEADER)
            for i, j in enumerate(demo.judged, 1):
                print(format_judged(i, j))
            print(summarize(demo.judged, demo.pipeline.alpha))
            outcome.update(ok=True, message=f"swiped out {len(expected)} words of {sentence!r}")
            root.after(300, root.destroy)

        root.after(200, wait_for, lambda: demo.pipeline is not None or "could not" in demo.status.cget("text"),
                   after_load, "the models")

    if self_test:
        def closed():
            outcome.update(ok=False, message=outcome["message"] or "the window was closed before the self-test finished")
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", closed)

    root.mainloop()

    if self_test:
        if not outcome["ok"]:
            outcome["message"] = outcome["message"] or "the window closed before the self-test finished"
            raise SystemExit(f"demo self-test failed: {outcome['message']}")
        print(f"demo self-test passed: {outcome['message']}")

    return outcome
