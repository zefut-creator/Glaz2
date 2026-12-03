#!/usr/bin/env python3
"""ASCII crimson eye that follows a nickname instead of the mouse cursor.

Usage:
  python eye_nick.py --nick Sayhek --out eye_sayhek.mp4 [--audio original.mp4]
  python eye_nick.py --nick Sayhek --png-at 0,2,7.5   # save preview PNGs

Needs: numpy, Pillow, ffmpeg in PATH.
"""
import argparse
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 576, 1024
CW, CH = 5, 8                    # ASCII cell size in px
EC, ER = 115, 50                 # eye grid (cols, rows)
EW, EH = EC * CW, ER * CH        # 575 x 400
EX0, EY0 = 0, 200                # eye window position
ECX, ECY = EX0 + EW / 2, EY0 + EH / 2
FPS = 30
DUR = 15.2

MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONOB = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
RAMP = " .,:;-~=+*x#%&@"
WHITE = np.array([236, 236, 236], np.float32)
CRIMSON = np.array([214, 24, 50], np.float32)

# nickname path: (time s, x px, y px) -> eased between points
PATH = [
    (0.0, 290, 420), (1.5, 140, 300), (3.0, 470, 330), (4.5, 400, 560),
    (6.0, 110, 600), (7.0, 300, 520), (7.35, 500, 290), (9.0, 470, 310),
    (9.8, 480, 300), (10.1, 90, 420), (12.0, 100, 780), (13.5, 380, 830),
    (15.2, 290, 420),
]
BLINKS = [3.3, 8.2, 12.6]


def nick_pos(t):
    t = min(max(t, 0), PATH[-1][0])
    for (t0, x0, y0), (t1, x1, y1) in zip(PATH, PATH[1:]):
        if t0 <= t <= t1:
            k = (t - t0) / (t1 - t0)
            k = k * k * (3 - 2 * k)
            return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
    return PATH[-1][1], PATH[-1][2]


# ---------- glyph atlas ----------
def build_atlas():
    f = ImageFont.truetype(MONOB, 8)
    out = []
    for ch in RAMP:
        im = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(im).text((0, -1), ch, font=f, fill=255)
        a = np.asarray(im, np.float32) / 255
        out.append(np.clip(a * 1.6, 0, 1))
    return np.stack(out)


ATLAS = build_atlas()
NCH = len(RAMP)

# ---------- eye field ----------
cx = (np.arange(EC) + 0.5) * CW
cy = (np.arange(ER) + 0.5) * CH
U = np.broadcast_to(((cx - EW / 2) / (EW / 2))[None, :], (ER, EC)).astype(np.float32)
V = np.broadcast_to(((cy - EH / 2) / (EW / 2))[:, None], (ER, EC)).astype(np.float32)
NZ = np.random.RandomState(7).rand(ER, EC).astype(np.float32)
AU = np.abs(U)


def eye_field(yaw, pitch, pupil, lid, t):
    ix, iy = yaw * 0.42, pitch * 0.16
    half = 0.62 * lid * np.clip(1 - AU ** 1.7, 0, 1) ** 0.75
    inside = np.abs(V) < half
    du = (U - ix) / (1 - 0.18 * abs(yaw))
    dv = V - iy
    d = np.sqrt(du * du + dv * dv) / 0.46
    ang = np.arctan2(dv, du)
    streak = 0.5 + 0.5 * np.sin(ang * 38 + 2.5 * np.sin(ang * 5 + t * 0.4))
    pr = 0.38 * pupil

    # iris
    L_iris = 0.30 + 0.62 * streak * (0.35 + 0.65 * np.clip(d, 0, 1))
    R_iris = 0.10 + 0.85 * streak
    ring = (d > 0.86) & (d < 1.04)
    L_iris = np.where(ring, 0.07, L_iris)
    pup = d < pr
    L_iris = np.where(pup, 0.0, L_iris)
    hx, hy = ix - 0.09, iy - 0.09
    hl = ((U - hx) ** 2 + (V - hy) ** 2) < 0.035 ** 2
    L_iris = np.where(hl, 1.0, L_iris)
    R_iris = np.where(hl, 0.0, R_iris)

    # sclera
    edge = np.abs(V) / (half + 1e-4)
    L_scl = (0.80 - 0.42 * AU ** 2) * (1 - 0.55 * np.clip(edge, 0, 1) ** 4)
    ang_k = np.arctan2(V, U - np.sign(U) * 1.0)
    vein = (np.sin(ang_k * 30 + NZ * 2.0) > 0.7) * np.clip(AU - 0.3, 0, 1)
    R_scl = 0.12 * AU + 0.75 * vein
    arc = (d > 1.38) & (d < 1.52)
    L_scl = np.where(arc, L_scl * 0.18, L_scl)

    # outside the lids: gothic hatch
    hatch = (np.sin((U * 0.8 + V) * 70) > 0.9) * 0.2
    L_out = 0.06 + 0.30 * (NZ > 0.84) * (0.4 + 0.6 * np.clip(-U * 0.5 + V + 0.6, 0, 1)) + hatch * 0.5
    R_out = np.full_like(L_out, 0.9)
    near = (~inside) & ((np.abs(V) - half) < 0.05)
    L_out = np.where(near, 0.03, L_out)

    L = np.where(inside, np.where(d < 1.0, L_iris, L_scl), L_out)
    R = np.where(inside, np.where(d < 1.0, R_iris, R_scl), R_out)
    return np.clip(L, 0, 1) ** 0.7, np.clip(R, 0, 1)


def compose_eye(L, R, g, rng):
    idx = np.floor(L * (NCH - 1) + (NZ - 0.5) * 0.9 + 0.5).astype(int)
    idx = np.clip(idx, 0, NCH - 1)
    col = (WHITE[None, None] * (1 - R[..., None]) + CRIMSON[None, None] * R[..., None])
    col = col * (0.35 + 0.65 * L[..., None])
    if g > 0.05:  # glitch: row shifts + dead blocks
        for _ in range(int(2 + 8 * g)):
            r0 = rng.randint(ER)
            h = rng.randint(1, 4)
            s = int(rng.randint(-10, 11) * g)
            idx[r0:r0 + h] = np.roll(idx[r0:r0 + h], s, axis=1)
            col[r0:r0 + h] = np.roll(col[r0:r0 + h], s, axis=1)
    m = ATLAS[idx].transpose(0, 2, 1, 3).reshape(EH, EW)
    cb = np.repeat(np.repeat(col, CH, 0), CW, 1)
    img = m[..., None] * cb
    if g > 0.05:
        s = int(round(4 * g))
        img[..., 0] = np.roll(img[..., 0], s, axis=1)
        img[..., 1:] = np.roll(img[..., 1:], -s, axis=1)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------- static scene ----------
def build_bg(nick):
    bg = Image.new("RGB", (W, H), (3, 3, 6))
    d = ImageDraw.Draw(bg)
    f9 = ImageFont.truetype(MONO, 9)
    f8 = ImageFont.truetype(MONO, 8)
    code = [
        "    lid_open = float(np.clip(base_open * (1.0 - manual_blink), 0.02, 0.88))",
        "    return self.yaw, self.pitch, self.pupil_scale, lid_open, threat",
        "",
        "def render_frame(self, t: float, yaw: float, pitch: float,",
        "                 pupil_scale: float, lid_open: float, threat: float,",
        "                 glitch: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:",
        '    """Renders the 3D spherical gothic crimson-black-white ASCII eye (115x50)."""',
    ]
    for i, ln in enumerate(code):
        d.text((6, 14 + i * 12), ln, font=f9, fill=(120, 130, 150) if i % 3 else (150, 110, 120))
    # window chrome
    d.rectangle([0, 182, W - 1, 199], fill=(190, 190, 195))
    d.text((8, 186), f"Eye - {nick}", font=f9, fill=(20, 20, 24))
    d.text((W - 48, 185), "_  [] x", font=f9, fill=(20, 20, 24))
    d.rectangle([0, 182, W - 1, EY0 + EH + 1], outline=(70, 70, 80))
    lines2 = [
        "rad * (1.0 + warp_zone * (1.0 / max(0.48, pupil_scale) - 1.0) * 0.52),",
        "u_samp = 0.50 + np.cos(ang) * rad_warped",
        "v_samp = 0.50 + np.sin(ang) * rad_warped",
        "ref_iris_rgb = self._sample_tex(u_samp, v_samp)",
        "ref_lum = 0.30 * ref_iris_rgb[..., 0] + 0.59 * ref_iris_rgb[..., 1]",
        "# --- ANATOMICAL 3D EYEBALL LAYERS (Gothic Xerox Ink Style) ---",
    ]
    for i, ln in enumerate(lines2):
        d.text((6, 618 + i * 12), ln, font=f9, fill=(110, 130, 190) if i < 5 else (90, 130, 110))
    d.rectangle([0, 720, W, 724], fill=(10, 10, 14))
    d.text((6, 732), f"PS C:\\Antigravity\\{nick.lower()}> python eye_nick.py", font=f8, fill=(170, 170, 175))
    d.text((6, 744), "[ENGINE] Eye - Crimson :: 3D Spherical Ink ASCII (5,750 glyphs)", font=f8, fill=(220, 60, 70))
    d.text((6, 756), f"[SHADER] Gothic 3-Tone Xerox Ramp | {FPS}.0 FPS | Target: {nick}", font=f8, fill=(220, 60, 70))
    return bg


def build_nick_tile(nick):
    f = ImageFont.truetype(MONOB, 34)
    tw = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(nick, font=f))
    pad = 30
    tile = Image.new("RGBA", (tw + 2 * pad, 44 + 2 * pad), (0, 0, 0, 0))
    glow = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((pad, pad), nick, font=f, fill=(255, 30, 60, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(9))
    tile = Image.alpha_composite(tile, glow)
    tile = Image.alpha_composite(tile, glow)
    dd = ImageDraw.Draw(tile)
    dd.text((pad + 2, pad + 2), nick, font=f, fill=(120, 0, 20, 255))
    dd.text((pad, pad), nick, font=f, fill=(255, 245, 245, 255))
    return tile


def frames(nick):
    bg = build_bg(nick)
    tile = build_nick_tile(nick)
    f8 = ImageFont.truetype(MONO, 8)
    yaw = pitch = 0.0
    pupil = 1.0
    g = 0.0
    prev = nick_pos(0)
    rng = np.random.RandomState(3)
    n = int(DUR * FPS)
    for i in range(n):
        t = i / FPS
        nx, ny = nick_pos(t)
        speed = np.hypot(nx - prev[0], ny - prev[1]) * FPS
        prev = (nx, ny)
        dist = np.hypot(nx - ECX, ny - ECY)
        ty = float(np.clip((nx - ECX) / 288 * 1.1, -1, 1))
        tp = float(np.clip((ny - ECY) / 288 * 1.4, -1, 1))
        yaw += (ty - yaw) * 0.22
        pitch += (tp - pitch) * 0.22
        tpu = 1.0 + 0.5 * min(speed / 1500, 1) - 0.25 * max(0, 1 - dist / 300)
        pupil += (tpu - pupil) * 0.18
        overdrive = speed > 900
        if overdrive:
            g = 1.0
        else:
            g *= 0.86
            if rng.rand() < 0.012:
                g = max(g, 0.35)
        blink = 0.0
        for b in BLINKS:
            if 0 <= t - b < 0.26:
                blink = np.sin((t - b) / 0.26 * np.pi)
        lid = float(np.clip(0.88 * (1 - blink), 0.04, 0.88))
        L, R = eye_field(yaw, pitch, pupil, lid, t)
        eye = compose_eye(L, R, g, rng)
        fr = np.asarray(bg).copy()
        fr[EY0:EY0 + EH, EX0:EX0 + EW] = eye
        im = Image.fromarray(fr)
        d = ImageDraw.Draw(im)
        st = f"[NICK] x={int(nx):04d} y={int(ny):04d} | yaw={yaw:+.2f} pitch={pitch:+.2f} | pupil={pupil:.2f}"
        d.text((6, 768), st + ("  [OVERDRIVE]" if overdrive else ""), font=f8, fill=(220, 60, 70))
        im.paste(tile, (int(nx - tile.width / 2), int(ny - tile.height / 2)), tile)
        yield t, im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nick", default="Sayhek")
    ap.add_argument("--out", default="eye_nick.mp4")
    ap.add_argument("--audio", default=None, help="optional file to take the audio track from")
    ap.add_argument("--png-at", default=None, help="comma-separated seconds to dump as PNG instead of video")
    a = ap.parse_args()
    if a.png_at:
        want = [float(x) for x in a.png_at.split(",")]
        for t, im in frames(a.nick):
            for w in want:
                if abs(t - w) < 0.5 / FPS:
                    im.save(f"preview_{w}.png")
        return
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if a.audio:
        cmd += ["-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for _, im in frames(a.nick):
        p.stdin.write(im.tobytes())
    p.stdin.close()
    p.wait()


if __name__ == "__main__":
    main()
