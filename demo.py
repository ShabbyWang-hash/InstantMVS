"""Generate a calibrated nine-camera stereo fixture with two textured foreground surfaces."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def render(x, y, cx, cy):
    # Analytic intersections of parallel camera rays with a plane, a sloped card and a sphere.
    z = np.full_like(x, 4.6)
    tile = 3.6 / (1 - .30 * x) + .30 * cx / (1 - .30 * x)
    tx, ty = x * tile + cx, y * tile + cy
    card = (np.abs(tx + .59) < .62) & (np.abs(ty + .04) < .73)
    z[card] = tile[card]
    a = 1 + x*x + y*y
    b = 3.15 - x * (cx - .56) - y * (cy - .07)
    c = (cx - .56)**2 + (cy - .07)**2 + 3.15**2 - .58**2
    disc = b*b - a*c
    hit = (b - np.sqrt(np.maximum(0., disc))) / a
    orb = (disc > 0) & (hit < z)
    z[orb] = hit[orb]
    u, v = x * z + cx, y * z + cy
    light = np.ones_like(x)
    light[orb] = np.clip((3.15-z[orb]-.45*(u[orb]-.56)-.42*(v[orb]-.07))/.69, .04, 1)
    base = np.empty(x.shape + (3,), dtype=np.float32)
    base[:] = (54, 87, 113)
    base[card] = (41, 165, 147)
    base[orb] = (227, 136, 43)
    pat = 18*np.sin(37*u+7*np.sin(23*v)) + 10*np.cos(94*v-45*u)
    rng = np.random.default_rng(2026)
    for f, amp in [(13, 20), (65, 15), (172, 11)]:
        noise = rng.normal(0, amp, (1024,1024)).astype(np.float32)
        pat += noise[np.floor(v*f).astype(int)%1024,np.floor(u*f).astype(int)%1024]
    return np.clip(base * (.43+.57*light[..., None]) + pat[..., None], 0, 255).astype(np.uint8)


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'images').mkdir()
    (folder/'cams').mkdir()
    w,h,f = 1280, 896, 1060
    y, x = np.indices((h,w), dtype=np.float32)
    x,y = (x-w/2)/f, (y-h/2)/f
    grid = [(u*.14,v*.13) for v in (-1,0,1) for u in (-1,0,1)]
    lines = [str(len(grid))]
    for i,(cx,cy) in enumerate(grid):
        pic = Image.fromarray(render(x, y, cx, cy))
        pic.save(folder/'images'/f'{i:08}.jpg', quality=93, subsampling=2, progressive=False)
        extrinsic = f"extrinsic\n1 0 0 {-cx}\n0 1 0 {-cy}\n0 0 1 0\n0 0 0 1\n"
        intrinsic = f"intrinsic\n{f} 0 {w/2}\n0 {f} {h/2}\n0 0 1\n"
        (folder/'cams'/f'{i:08}_cam.txt').write_text(
            f"{extrinsic}\n{intrinsic}\n2.0 0.015625 192 5.0\n")
        pairs = [f"{j} 1" for j in range(len(grid)) if j != i]
        lines.extend([str(i), f"{len(pairs)} " + " ".join(pairs)])
    (folder/'pair.txt').write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    fixture(parser.parse_args().new_directory)

