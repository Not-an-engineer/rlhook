"""The network window. Runs on its own: ``python _window.py`` reads frames from stdin.

This file only needs pygame and numpy, so the window opens quickly and never
slows down training.
"""
import os
import pickle
import queue
import signal
import struct
import sys
import threading
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np  # noqa: E402
import pygame  # noqa: E402

BACK, PANEL, LINE = (15, 18, 23), (31, 37, 46), (52, 61, 73)
INK, DIM = (232, 235, 240), (142, 152, 166)
PLUS, MINUS = (64, 200, 160), (240, 128, 84)
_fonts: dict = {}


def write(surface, text, x, y, colour, size, align="left", bold=False):
    """Draw text and return its width. ``y`` is the middle of the line."""
    key = (max(8, round(size)), bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont("segoeui,helveticaneue,dejavusans,arial", key[0], bold=bold)
    img = _fonts[key].render(str(text), True, colour)
    left = x - (img.get_width() if align == "right" else img.get_width() // 2 if align == "center" else 0)
    surface.blit(img, (round(left), round(y - img.get_height() / 2)))
    return img.get_width()


def mix(colour, amount, back=BACK):
    """Fade a colour into the background."""
    a = min(1.0, max(0.0, float(amount)))
    return tuple(round(b + (c - b) * a) for c, b in zip(colour, back))


class NetworkPanel:
    """Draws one network. ``dots`` is the most dots per layer, or "all"."""

    def __init__(self, dots=12):
        self.limit = 12 if dots == "all" else max(1, int(dots))
        self.all = dots == "all"
        self.spec = self.weights = self.frame = None
        self.shown, self.busy, self.acts = [], [], []
        self.picked = 0.0
        self.cache = self.job = self.cache_key = None
        self.version = 0

    # -- data ---------------------------------------------------------------
    def feed(self, message):
        """Take in a "spec", "weights" or "frame" message."""
        kind = message["type"]
        if kind == "spec":
            self.spec, self.frame, self.weights = message, None, None
            self.shown, self.acts = [], []
            self.busy = [np.zeros(n, np.float32) for n in message["sizes"]]
        elif self.spec is None:
            return
        elif kind == "weights":
            self.weights = [np.asarray(w, np.float32) for w in message["weights"]]
            self.peaks = [max(1e-6, float(np.abs(w).max())) for w in self.weights]
            self.reach = [np.abs(w).sum(axis=0) for w in self.weights]
            self.version += 1
        else:
            self.frame = message
            target = [np.asarray(a, np.float32) for a in message["acts"]]
            self.acts = target if not self.acts else [a + (t - a) * 0.6 for a, t in zip(self.acts, target)]
            for busy, a in zip(self.busy, self.acts):
                busy += (np.abs(a) - busy) * 0.1

    def room(self, i):
        """How many dots of layer ``i`` the short view shows. Inputs and outputs get more, since they have names."""
        n = self.spec["sizes"][i]
        ends = i in (0, len(self.spec["sizes"]) - 1)
        return n if n <= self.limit * (2 if ends else 1) else self.limit

    @property
    def hidden_dots(self):
        """How many dots are left out in the short view."""
        return 0 if self.spec is None else sum(n - self.room(i) for i, n in enumerate(self.spec["sizes"]))

    def choose(self, now):
        """Pick the busiest dots of each layer. Dots only leave if others are clearly busier."""
        sizes = self.spec["sizes"]
        if self.all:
            self.shown = [np.arange(n) for n in sizes]
            return
        if self.shown and [len(s) for s in self.shown] == [self.room(i) for i in range(len(sizes))] and now - self.picked < 2:
            return
        self.picked, old = now, self.shown
        self.shown = []
        for i, n in enumerate(sizes):
            if n == self.room(i):
                self.shown.append(np.arange(n))
                continue
            score = self.busy[i] * (self.reach[i] if i < len(self.reach) else 1) + 1e-9 * np.arange(n, 0, -1)
            if i < len(old) and len(old[i]) == self.limit:
                score = score.copy()
                score[old[i]] *= 1.6
            if i == 0:  # inputs with a name always come first
                score = score + 1e6 * np.array([bool(name) for name in self.spec["inputs"]])
            self.shown.append(np.sort(np.argsort(score)[-self.limit :]))

    # -- drawing ------------------------------------------------------------
    def layout(self, rect, k):
        """Where every shown dot goes."""
        x, y, w, h = rect
        pictures = self.frame.get("pictures") or {}
        left = x + (150 if any(self.spec["inputs"]) else 40) * k + (130 * k if pictures else 0)
        right, top, bottom = x + w - 190 * k, y + 14 * k, y + h - (48 if any(self.spec["kinds"]) else 34) * k
        columns = []
        for i, idx in enumerate(self.shown):
            cx = left + (right - left) * i / max(1, len(self.shown) - 1)
            gap = min((bottom - top) / max(1, len(idx)), 54 * k)
            start = (top + bottom) / 2 - gap * (len(idx) - 1) / 2
            columns.append((cx, start + gap * np.arange(len(idx)), gap))
        return columns

    def draw(self, surface, rect, k=1.0, now=None):
        """Draw into ``rect`` of ``surface``. ``k`` scales text and margins."""
        now = time.time() if now is None else now
        if self.spec is None or self.frame is None or self.weights is None:
            write(surface, "Waiting for the network", rect[0] + rect[2] / 2, rect[1] + rect[3] / 2, DIM, 17 * k, "center")
            return
        self.choose(now)
        columns = self.layout(rect, k)
        if self.all:
            self.draw_all_lines(surface, rect, columns, k)
        else:
            self.draw_lines(surface, columns, k)
        self.draw_dots(surface, columns, k)
        self.draw_labels(surface, rect, columns, k)

    def draw_lines(self, surface, columns, k):
        todo = []
        for i, w in enumerate(self.weights):
            part = w[np.ix_(self.shown[i + 1], self.shown[i])]
            use = part * self.acts[i][self.shown[i]]
            glow = np.abs(use) / max(1e-6, float(np.abs(use).max()))
            size = np.abs(part) / max(1e-6, float(np.abs(part).max()))
            (x0, y0, _), (x1, y1, _) = columns[i], columns[i + 1]
            for j, a in np.ndindex(part.shape):
                todo.append((glow[j, a], size[j, a], part[j, a] > 0, x0, y0[a], x1, y1[j]))
        todo.sort(key=lambda t: t[0])
        for glow, size, up, x0, y0, x1, y1 in todo:
            colour, width = mix(PLUS if up else MINUS, 0.08 + 0.85 * glow), (0.6 + 3.4 * size) * k
            if width < 1.5:
                pygame.draw.aaline(surface, colour, (x0, y0), (x1, y1))
            else:  # a thin polygon with smooth edges
                nx, ny = y0 - y1, x1 - x0
                s = width / 2 / max(1e-6, (nx * nx + ny * ny) ** 0.5)
                nx, ny = nx * s, ny * s
                shape = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
                pygame.draw.polygon(surface, colour, shape)
                pygame.draw.aalines(surface, colour, True, shape)

    def draw_all_lines(self, surface, rect, columns, k):
        """Tens of thousands of lines: draw them bit by bit on the side, then swap."""
        size = (max(1, round(rect[2])), max(1, round(rect[3])))
        if self.job is None and self.cache_key != (self.version, size):
            self.job = self.line_job(size, rect, columns, (self.version, size))
        if self.job is not None:
            end = time.perf_counter() + 0.012
            for _ in self.job:
                if time.perf_counter() > end:
                    break
            else:
                self.job = None
        if self.cache is not None:
            if self.cache.get_size() == size:
                surface.blit(self.cache, (round(rect[0]), round(rect[1])))
        else:
            write(surface, "Drawing every line", rect[0] + rect[2] / 2, rect[1] + rect[3] - 30 * k, DIM, 15 * k, "center")

    def line_job(self, size, rect, columns, key):
        fresh = pygame.Surface(size)
        fresh.fill(BACK)
        for i, w in enumerate(self.weights):
            (x0, y0, _), (x1, y1, _) = columns[i], columns[i + 1]
            flat = w.ravel()
            order = np.argsort(np.abs(flat))
            crowd = min(1.0, (400 / max(1, flat.size)) ** 0.25)
            for n, spot in enumerate(order):
                j, a = divmod(int(spot), w.shape[1])
                v = flat[spot] / self.peaks[i]
                colour = mix(PLUS if v > 0 else MINUS, 0.05 + 0.95 * abs(v) ** (1 + (1 - crowd) * 1.2))
                pygame.draw.line(fresh, colour, (x0 - rect[0], y0[a] - rect[1]), (x1 - rect[0], y1[j] - rect[1]))
                if n % 200 == 0:
                    yield
        self.cache, self.cache_key = fresh, key

    def draw_dots(self, surface, columns, k):
        for i, (cx, ys, gap) in enumerate(columns):
            r = max(1.2, min(11 * k, gap * 0.36))
            a = self.acts[i][self.shown[i]]
            peak = max(1e-6, float(np.abs(self.acts[i]).max()))
            strength = np.asarray(self.frame["strength"])[self.shown[i]] if i == len(columns) - 1 else np.abs(a) / peak
            for y, v, s in zip(ys, a, strength):
                colour = mix(PLUS if v >= 0 or i == len(columns) - 1 else MINUS, 0.12 + 0.88 * s, PANEL)
                pygame.draw.circle(surface, colour, (cx, y), r)
                if r > 4:
                    pygame.draw.circle(surface, DIM if s > 0.05 else LINE, (cx, y), r, max(1, round(k)))

    def draw_labels(self, surface, rect, columns, k):
        cx, ys, gap = columns[0]
        size = min(15 * k, gap * 0.8)
        if size >= 8:
            for y, n in zip(ys, self.shown[0]):
                name = self.spec["inputs"][n]
                if name:
                    value = self.frame["values"][n]
                    end = cx - 20 * k - write(surface, value, cx - 20 * k, y, INK, size, "right")
                    if len(name) > 14:
                        name = name[:13] + "…"
                    write(surface, name, end - 8 * k, y, DIM, size, "right")
        cx, ys, gap = columns[-1]
        size = min(16 * k, gap * 0.8)
        if size >= 8:
            for y, n in zip(ys, self.shown[-1]):
                chosen = self.frame["chosen"][n]
                wide = write(surface, str(self.spec["outputs"][n])[:16], cx + 20 * k, y, INK if chosen else DIM, size, bold=bool(chosen))
                write(surface, self.frame["texts"][n], cx + 30 * k + wide, y, INK if chosen else DIM, size)
        for i, (cx, _, _) in enumerate(columns):
            total, shown = self.spec["sizes"][i], len(self.shown[i])
            note = f"{shown} of {total:,}" if shown < total else f"{total:,}"
            if self.spec["kinds"][i]:
                write(surface, self.spec["kinds"][i], cx, rect[1] + rect[3] - 28 * k, DIM, 13 * k, "center")
            write(surface, note, cx, rect[1] + rect[3] - 12 * k, DIM, 13 * k, "center")
        y = rect[1] + 20 * k
        for name, picture in (self.frame.get("pictures") or {}).items():
            img = pygame.surfarray.make_surface(np.asarray(picture).swapaxes(0, 1))
            side = 120 * k
            zoom = side / max(img.get_size())
            img = pygame.transform.scale(img, (max(1, round(img.get_width() * zoom)), max(1, round(img.get_height() * zoom))))
            surface.blit(img, (round(rect[0] + 14 * k), round(y)))
            write(surface, name or "picture", rect[0] + 14 * k, y + img.get_height() + 13 * k, DIM, 13 * k)
            y += img.get_height() + 36 * k


def _reader(stream, inbox):
    try:
        while True:
            head = stream.read(4)
            if len(head) < 4:
                break
            inbox.put(pickle.loads(stream.read(struct.unpack("<I", head)[0])))
    except (EOFError, OSError, pickle.UnpicklingError):
        pass
    inbox.put(None)


def main():
    dots = sys.argv[1] if len(sys.argv) > 1 else "12"
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C stops the training, not this window
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    inbox: queue.Queue = queue.Queue()
    threading.Thread(target=_reader, args=(sys.stdin.buffer, inbox), daemon=True).start()
    pygame.display.init()
    pygame.font.init()
    info = pygame.display.Info()
    k = max(0.6, min(info.current_w * 0.6 / 1000, info.current_h * 0.7 / 640))
    pygame.display.set_mode((round(1000 * k), round(640 * k)), pygame.RESIZABLE)
    pygame.display.set_caption("RLHook network")
    panels, show_all, clock, finished = {}, dots == "all", pygame.time.Clock(), False
    while True:
        while not inbox.empty():
            message = inbox.get()
            if message is None:
                finished = True
            else:
                name = message["panel"]
                if name not in panels:
                    panels[name] = NetworkPanel(12 if dots == "all" else int(dots))
                    panels[name].all = show_all
                panels[name].feed(message)
        screen = pygame.display.get_surface()
        w, h = screen.get_size()
        k = max(0.5, min(w / 1000 / max(1, len(panels)) ** 0.5, h / 640))
        button = pygame.Rect(w - 190 * k, 14 * k, 172 * k, 36 * k)
        can_expand = show_all or any(p.hidden_dots for p in panels.values())
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            clicked = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and button.collidepoint(event.pos)
            if can_expand and (clicked or (event.type == pygame.KEYDOWN and event.key == pygame.K_a)):
                show_all = not show_all
                for p in panels.values():
                    p.all, p.shown = show_all, []
        screen.fill(BACK)
        for i, (_, p) in enumerate(sorted(panels.items())):
            left = i * w / len(panels)
            wide = w / len(panels)
            if p.spec:
                write(screen, p.spec["title"], left + 24 * k, 32 * k, INK, 21 * k, bold=True)
            if p.frame:
                write(screen, p.frame["head"], left + 24 * k, 60 * k, DIM, 15 * k)
            p.draw(screen, (left, 84 * k, wide, h - 92 * k), k)
        if can_expand:
            over = button.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(screen, LINE if over else PANEL, button, border_radius=round(8 * k))
            write(screen, "Show busiest dots" if show_all else "Show every dot", button.centerx, button.centery, INK, 15 * k, "center")
        if finished:
            write(screen, "Finished", w - 24 * k, 66 * k, DIM, 14 * k, "right")
        pygame.display.flip()
        clock.tick(30)


if __name__ == "__main__":
    main()
