"""Object segmentation on a moving belt.

Classic background subtraction does not work here: the belt itself moves,
so its texture changes every frame. Instead the belt's appearance is
modelled per row of the rectified plane (a row runs along the flow, so most
of it is bare belt): the median Lab colour of each row is the belt colour
there, recomputed every frame. That makes it follow lighting changes
immediately and handles light falling off across the belt.

A pixel is "object" when it differs from its row's belt colour. Brightness is
compared as a ratio (log), not a difference, so a dimmer scene keeps the
same contrast, and it is weighted lower than colour so soft shadows are
mostly ignored.

Touching objects come out as one blob. Each blob is split where either
  * its width pinches (round items touching), or
  * a straight edge runs across most of it (flush boxes have a visible seam),
as long as both halves are at least a minimum object length. That stops a
printed label or a can's rim from being cut into two objects.
"""
import cv2
import numpy as np


class Detection:
    __slots__ = ("x0", "y0", "x1", "y1", "cx", "cy", "area", "contour")

    def __init__(self, x0, y0, x1, y1, area, contour):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.cx, self.cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.area = area
        self.contour = contour          # (N,2) belt-plane px


class BeltObjectDetector:
    def __init__(self, mm_per_px, min_object_mm=70.0, thresh=16.0, edge_margin_mm=25.0):
        self.s = mm_per_px
        self.min_len_px = min_object_mm / mm_per_px
        self.thresh = thresh
        self.edge_px = int(round(edge_margin_mm / mm_per_px))
        self.model = None
        k = max(3, int(round(12 / mm_per_px)) | 1)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.mask = None
        self.dist = None

    def _difference(self, rect):
        blur = cv2.GaussianBlur(rect, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        samp = lab[:, ::4]                                     # every 4th px is plenty
        if self.mask is None:
            model = np.median(samp, axis=1)                    # (H,3) belt colour per row
        else:
            # learn only from pixels that were bare belt last frame, so a
            # lane crowded with objects cannot turn "object" into "belt".
            # Covered pixels are filled with last frame's belt colour (scaled
            # by the overall brightness change), so a row that is mostly
            # covered keeps its old value while lighting is still followed.
            busy = cv2.dilate(self.mask, self.k_close)[:, ::4] > 0
            free = ~busy
            gain = 1.0
            if free.any():
                cur = np.median(samp[..., 0][free])
                ref = np.median(np.broadcast_to(self.model[:, None, 0], free.shape)[free])
                gain = cur / max(ref, 1.0)
            fill = self.model.copy()
            fill[:, 0] *= gain
            vals = np.where(busy[..., None], fill[:, None, :], samp)
            model = np.median(vals, axis=1)
        model = cv2.GaussianBlur(model.astype(np.float32).reshape(-1, 1, 3), (1, 9), 0).reshape(-1, 3)
        self.model = model
        L = lab[..., 0]
        dl = np.abs(np.log((L + 8.0) / (model[None, :, 0].T + 8.0)))
        dab = np.sqrt((lab[..., 1] - model[:, None, 1]) ** 2 + (lab[..., 2] - model[:, None, 2]) ** 2)
        dist = np.sqrt((55.0 * dl) ** 2 + (1.6 * dab) ** 2)
        # noise level of the bare belt, so a busier texture raises the bar.
        # One value for the whole belt: a per-row estimate gets inflated in
        # rows that cross other objects and then drops weak (dark) objects.
        ds = dist[::2, ::4]
        mad = np.median(np.abs(ds - np.median(ds, axis=1, keepdims=True)), axis=1)
        noise = 1.4826 * float(np.median(mad))
        thr = max(self.thresh, 5.0 * noise)
        return dist, thr, lab

    def detect(self, rect):
        dist, thr, lab = self._difference(rect)
        mask = (dist > thr).astype(np.uint8) * 255
        if self.edge_px:
            mask[:self.edge_px] = 0
            mask[-self.edge_px:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        opened = mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        self.mask, self.dist = mask, dist

        L = lab[..., 0]
        gx = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3))

        n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        dets = []
        min_area = (self.min_len_px * 0.6) ** 2
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < min_area or w < self.min_len_px * 0.5:
                continue
            sub = (lbl[y:y + h, x:x + w] == i).astype(np.uint8)
            # judge splits on the mask before closing: closing fills the
            # narrow waist between two round items that touch
            sub = sub & (opened[y:y + h, x:x + w] > 0).astype(np.uint8)
            # fill holes (glare, labels, dark print) so they cannot look
            # like a gap between two objects
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(sub, cnts, -1, 1, -1)
            for piece, (ox, oy) in self._split(sub, gx[y:y + h, x:x + w], gy[y:y + h, x:x + w]):
                if piece.sum() < min_area:
                    continue
                cnts, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                c = max(cnts, key=cv2.contourArea)
                bx, by, bw, bh = cv2.boundingRect(c)
                c = c.reshape(-1, 2) + (x + ox, y + oy)
                dets.append(Detection(x + ox + bx, y + oy + by, x + ox + bx + bw, y + oy + by + bh,
                                      float(piece.sum()), c))
        return dets

    # ---- splitting touching objects -------------------------------------
    def _cut_positions(self, m, g):
        """Find cut columns in blob mask m (h,w) using gradient-across-flow g."""
        h, w = m.shape
        min_len = int(self.min_len_px)
        if w < 2 * min_len:
            return None
        width = m.sum(axis=0).astype(np.float32)
        # seam: fraction of the blob's rows with a strong edge at this column
        # (looked for within a few px so a slightly tilted seam still counts)
        edge = ((g > 40) & (m > 0)).astype(np.uint8)
        edge = cv2.dilate(edge, np.ones((1, 5), np.uint8))
        # a seam between two touching items runs right across the blob, from
        # one side to the other; print or a label edge inside one item does
        # not, so the edge must also be present at both ends of the column
        cover = edge.sum(axis=0) / np.maximum(width, 1)
        rows = np.arange(h)[:, None]
        top = np.where(m > 0, rows, h).min(axis=0)
        bot = np.where(m > 0, rows, -1).max(axis=0)
        span = np.maximum(bot - top + 1, 1)
        band = np.maximum(3, (0.15 * span).astype(int))
        e_rows = np.where(edge > 0, rows, -1)
        first_edge = np.where(edge > 0, rows, h).min(axis=0)
        last_edge = e_rows.max(axis=0)
        reaches = (first_edge <= top + band) & (last_edge >= bot - band)
        seam = np.where(reaches, cover, 0.0)
        best, best_score = None, 0.0
        for c in range(min_len, w - min_len):
            left_w, right_w = width[:c].max(), width[c:].max()
            pinch = 1.0 - width[c] / max(1.0, min(left_w, right_w))
            score = max(pinch / 0.35, seam[c] / 0.8)
            if score >= 1.0 and score > best_score:
                best, best_score = c, score
        return best

    def _split(self, sub, gx, gy, depth=0):
        """Recursively split a blob along the flow, then across it."""
        if depth > 6:
            return [(sub, (0, 0))]
        c = self._cut_positions(sub, gx)
        if c is not None:
            out = []
            for part, off in ((sub[:, :c], 0), (sub[:, c + 1:], c + 1)):
                for p, (ox, oy) in self._split(self._trim(part), gx[:, off:off + part.shape[1]], gy[:, off:off + part.shape[1]], depth + 1):
                    out.append((p, (ox + off, oy)))
            return out
        r = self._cut_positions(sub.T, gy.T)
        if r is not None:
            out = []
            for part, off in ((sub[:r], 0), (sub[r + 1:], r + 1)):
                for p, (ox, oy) in self._split(part, gx[off:off + part.shape[0]], gy[off:off + part.shape[0]], depth + 1):
                    out.append((p, (ox, oy + off)))
            return out
        return [(sub, (0, 0))]

    @staticmethod
    def _trim(part):
        return part
