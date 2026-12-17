"""TileBac 14. Measure OM prediction gaps and coverage from stored 1024 masks."""

import argparse
import csv
import hashlib
import json
import math
import tarfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as coco
from scipy.spatial import cKDTree

# Fixed test cohort. The image and prediction bytes stay outside the repository.
INPUTS = {
    "11_boundary_continuity_per_instance.csv": "658a05dfc21616d547947ed311c5ff5c09b2cd5f5a6353ddcc14973480ae0979",
    "Tile_29474574_6_dyn_s_R2A_10-png_patch_0_0_s_R2A_10_png.rf.d9ad0c7e8f358fd600547a7753e8ca39.jpg": "171e3860a7184bb32e853a6699023c955ac4b3b092033f868564fec1a41c8d3d",
    "Tile_29474574_6_dyn_s_R2A_10-png_patch_0_1_s_R2A_10_png.rf.8f5d056c7f2b57eb67a9e390ff3307c4.jpg": "fde6ed50cb6b687eb708124fcb5fad9eb70dd338d4433a7b77f8361d8d2c510a",
    "Tile_29474574_6_dyn_s_R2A_10-png_patch_1_1_s_R2A_10_png.rf.b37d58bd2f7e46008e0ba867e4c2f90e.jpg": "25df4d36b7ac19e0a11b0ea75cb0b13c47ecd9107f23853ffda14c36ab3b5a04",
    "Tile_29474588_7_dyn_s_R2A_10-png_patch_0_0_s_R2A_10_png.rf.26a0547ffb6832b3da2ad2dbc403586e.jpg": "454881655d4931c4b90feb975cd02113c9d7e05f6081bb2ad828cba4e6b71421",
    "Tile_29474588_7_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png.rf.59a8de667649499c111a3b396d20f6d5.jpg": "215a4ccb563bab0be4a265db5426f46d49426629cd72bd3344d6a3f7f96334b9",
    "Tile_29474629_10_dyn_s_R2A_10-png_patch_1_1_s_R2A_10_png.rf.0fd82d8c381e1f88e11101f2a31dc48d.jpg": "b1469891c31fc2c3882bee0555a3510568993e9c5dfc6566fc875f354fc4d2ae",
    "Tile_29474769_20_dyn_s_R2A_10-png_patch_0_1_s_R2A_10_png.rf.6e9a5c8f5f3d6dd45edad39588ab19c3.jpg": "58e6a4d955ac21a1e84bcebc729ba1c1404e572ca1437c572a2028998ce1d63a",
    "Tile_29474783_21_dyn_s_R2A_10-png_patch_0_0_s_R2A_10_png.rf.8ba6b395b1cf775a81472b7246742c28.jpg": "e34c298cc4956b5b299f9c5ca9836463699a2c703b14218785fb3fe3127ff298",
    "Tile_29474796_22_dyn_s_R2A_10-png_patch_0_1_s_R2A_10_png.rf.e71d46ba28f1d44c06c4ac8f50cd5a9b.jpg": "1df93292971a5198476e49d3fefb28f6f2087694e0f0c2bfec6623e59d315eda",
    "Tile_29474839_25_dyn_s_R2A_10-png_patch_0_1_s_R2A_10_png.rf.a3fba617acda80e9f8db4fd6d936be2e.jpg": "fd47d0b848682162942466839447ceb31644a702c4cf37b3a2c141c5eef25e99",
    "Tile_29474867_27_dyn_s_R2A_10-png_patch_0_0_s_R2A_10_png.rf.25a5a9d7e8d3c9062336b91442d5661f.jpg": "7e0ced0e366c7780ac91abcd3ae6514e2b359ba545a70392e0227129c77d2b9d",
    "Tile_29474867_27_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png.rf.4e4dc125ad71759748be89138b972e5a.jpg": "6c2e67e0a5c166eeae24dedd1eb413e67c547d0ef17c181bcfb6caac41a64816",
    "Tile_29474867_27_dyn_s_R2A_10-png_patch_1_1_s_R2A_10_png.rf.5c23a2949a77b9ca57e0abc8d97bd2a7.jpg": "c095b35b5b0d713ed8e61912bdccc04a9d6fc44db1d4ba64eab9c1de77e4e31b",
    "Tile_29474881_28_dyn_s_R2A_10-png_patch_0_0_s_R2A_10_png.rf.14177d67bfda02948a52a99a811bb04d.jpg": "a8a810ce44de2872aae811189ff93986172d1efcfaf8e1412a24abe120f1c9c8",
    "Tile_29474894_29_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png.rf.572e4a368dc030c3d6f44650d08cdab4.jpg": "137f8c9cacd6d35a27165da2fb82825bdcccad88a70ceac15d703a7ae5459292",
    "Tile_29474908_30_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png.rf.40c10f980348f2d8c7a9f49315f26b4d.jpg": "44aff73e3946b9a8e161e28290c348a26594bb409a25d23553621d75884cc29b",
    "Tile_29474908_30_dyn_s_R2A_10-png_patch_1_1_s_R2A_10_png.rf.a7db85f71b044fe16b43f2a44544afc2.jpg": "1d03cede75a51853170cac4d037b177945cc5adf7f0b10510d92b97be81047f4",
    "Tile_29474965_34_dyn_s_R2A_10-png_patch_1_1_s_R2A_10_png.rf.01c54f43e474586253e81a6fd6c99d7b.jpg": "f0385d40c72650ced6a2aa7b3e905b95747739d41cc50bb64f1d344d5d86a139",
    "Tile_29474979_35_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png.rf.4528f43fa780cb4f24eae1a74f0845c8.jpg": "d9ab1ac7dad067b14cb7fceb25a02f3697d438a59dfa7074a40d88cd49287e89",
    "Tile_29475117_45_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png.rf.c624780989d2502e2a444a3feef81b8f.jpg": "79f669de37bd59e03ca67c88a8c4653e1d4c6879588abcd844bc3b1cf33a7f14",
    "Tile_29475132_46_dyn_s_R2A_10-png_patch_0_0_s_R2A_10_png.rf.43490a79f76f9399b1ddf026fa0cf74e.jpg": "cf392bbe6a368c1845a8e6bd992d3dd593e9049fa33b25a2dbdfcde21c97991e",
    "Tile_29475132_46_dyn_s_R2A_10-png_patch_0_1_s_R2A_10_png.rf.e32dda85921319c8b755255a1992a762.jpg": "4a54b7a63bf0d6eaf49eca3386e38dd8c12c9e239ada60525aa63b53a2fa3ef6",
    "Tile_29522645_4_dyn_s_R2A_14-png_patch_0_1_s_R2A_14_png.rf.81f8451eff5badf695ac22c0f764ada8.jpg": "2ddf88998bc235f0b4f6fe7d13908c6e72326f341ff76c75c1a24ae11b3985e8",
    "Tile_29522659_5_dyn_s_R2A_14-png_patch_0_0_s_R2A_14_png.rf.393b0287ee071d5e1e30ac5c0851593c.jpg": "9791197e524dcc33b7e889ab45890d003c31dccdb9d4d920e74d10fd4f81b3d3",
    "Tile_29522659_5_dyn_s_R2A_14-png_patch_1_1_s_R2A_14_png.rf.6ef29ee5a7fe80ea226c514dd14edb48.jpg": "0e6fd8c13731c1fe615505913434d370a8abcd777fae848f49a0fe44ee41d4a2",
    "Tile_29522673_6_dyn_s_R2A_14-png_patch_0_0_s_R2A_14_png.rf.bcbbae05839cc3fc16c399cacafcb2b2.jpg": "77e7272a757a13889d980d22088938ba4f4a2613856613c2899937f3f13c7294",
    "Tile_29522673_6_dyn_s_R2A_14-png_patch_0_1_s_R2A_14_png.rf.e83e03faaa9220e9b561889ccfd662b6.jpg": "9bc5b67121dd63665e06cc8ca832509ac97b4ff3f969e52ac07998855a7ab955",
    "Tile_29522714_9_dyn_s_R2A_14-png_patch_1_0_s_R2A_14_png.rf.7c1865deb08b0ce1c94f972bb91e47b5.jpg": "d088dadbad72cd7baa07af28892abfe2096d159ddec98c8408baf4ee0279d2e9",
    "Tile_29522714_9_dyn_s_R2A_14-png_patch_1_1_s_R2A_14_png.rf.389e00a1ba4ffda585079956367805e4.jpg": "4c7eb38a4726a9b032b710369784f947c3a41754e235f4fd10e912fad8d9ead7",
    "Tile_29522728_10_dyn_s_R2A_14-png_patch_0_0_s_R2A_14_png.rf.7488a3da76bf950cc04d4edfac65ed84.jpg": "ea3cfcc5717d02961bf6764bafd8dd56b55f3d64610dd5d37327fc1ee2383c5e",
    "Tile_29522756_12_dyn_s_R2A_14-png_patch_1_0_s_R2A_14_png.rf.bce3adf1de2a96413d6ee7e834c0b27a.jpg": "0440e72f59bd888221f2e63f5500c63fbc7177cdab11ab7ced0872f1d97dd28b",
    "Tile_29522756_12_dyn_s_R2A_14-png_patch_1_1_s_R2A_14_png.rf.32e3077a6736c6ad0d410f277b726170.jpg": "d98a2115ff33fab40cdeb575c2a29f35253ef3711b76a2a1b498390510935813",
    "Tile_29522771_13_dyn_s_R2A_14-png_patch_0_1_s_R2A_14_png.rf.b91312781136202170b6ea145cfcc401.jpg": "11e11b75c70b0488e795636774cc637997d93506d267768d5d4d8cc20a6c42f8",
    "Tile_29522771_13_dyn_s_R2A_14-png_patch_1_1_s_R2A_14_png.rf.aab14c931e578b7c87050c1e1ce17f1c.jpg": "e7b08d44fb1834851e1dfe6db82c5b2271be08af4b953130e69bfb18f7b7b38f",
    "Tile_29522785_14_dyn_s_R2A_14-png_patch_0_0_s_R2A_14_png.rf.b4c0920b2ee1ab50abd9515823032cf1.jpg": "f080579e5705a5a1bf808340816850fb0765ca3d1385a659040143edd53849df",
    "Tile_29522785_14_dyn_s_R2A_14-png_patch_1_0_s_R2A_14_png.rf.2bd844ed707a91cd3fdb4e49c51f84d5.jpg": "1b72e4e5ed16909c86afb368394f7045378b961cc8f2834e5188d30f4cfcbdf9",
    "Tile_29522812_16_dyn_s_R2A_14-png_patch_0_0_s_R2A_14_png.rf.a621885b7ef433d112ee66d3d4d5742a.jpg": "c95a567b34955489dde9e5dec47e3d9aa2a556fffa2602e27ebce856e1283b18",
    "Tile_29522812_16_dyn_s_R2A_14-png_patch_0_1_s_R2A_14_png.rf.43e0e03247bc17882c4960f5463097a1.jpg": "d7669caeffc5e3bf1ff3143bad8259ab53640284569142987776f0cc2431b30a",
    "Tile_29522812_16_dyn_s_R2A_14-png_patch_1_0_s_R2A_14_png.rf.16b43c00fb57a1998222eb8b70774d3d.jpg": "0b2513994884dddf6c405c355019140a0b65085f70e09a882266b4fc57a4081c",
    "Tile_29522826_17_dyn_s_R2A_14-png_patch_1_0_s_R2A_14_png.rf.dbb614ea8fde1a02fb5da99e683a40e4.jpg": "1770e2c53bf89241300d666e3eade7578276d79856f04d451516f17eb916049e",
    "Tile_29523105_37_dyn_s_R2A_14-png_patch_1_1_s_R2A_14_png.rf.6e48225e547ccc94708e0b4e78cb0b44.jpg": "bd94c30a170235006fc4d88ca1cba39441b232ac2d9f93a71df59ca5db40a573",
    "Tile_29523119_38_dyn_s_R2A_14-png_patch_1_0_s_R2A_14_png.rf.f2d749879349beb0e986e4fb6a50e42b.jpg": "d956eab2a9102729a45ffd351089f52e5d62e6de76af75c177a81063388289df",
    "Tile_30576439_5_dyn_s_MPSglu_3-png_patch_0_0_s_MPSglu_3_png.rf.fefc2e083a9fca28c3ad3331764bd353.jpg": "dbc846aa76de1b71bcaa937b8c313ca13efce14ff70b2beadc98fae4ebc862d7",
    "Tile_30576467_7_dyn_s_MPSglu_3-png_patch_0_1_s_MPSglu_3_png.rf.bfc342e58c329fce90ec114699c60368.jpg": "e4e029f61b869dd179884ae1abacb0a0dfc07841fa5a5140aa2ff6a1a7196056",
    "Tile_30576537_12_dyn_s_MPSglu_3-png_patch_0_0_s_MPSglu_3_png.rf.451d95baa3d13cf6fe5a1f2e02a69eda.jpg": "653faa524fe22930a9a53df8d89b58dd9a5732c819326fe8fe5d3fcc22dba43e",
    "Tile_30576537_12_dyn_s_MPSglu_3-png_patch_0_1_s_MPSglu_3_png.rf.4168f099a2ad4ba8a90ed53658e19cf1.jpg": "d484bb73f3efde0d53994578e51827b88a0026904bf41bbd9df124aeabef2370",
    "Tile_30576551_13_dyn_s_MPSglu_3-png_patch_0_1_s_MPSglu_3_png.rf.808684e40479cdfc1db78331b13ce78b.jpg": "26f40eafe382c5c0c7ea3a1aca2e38bfac79dce82723fefdafd04d394a191cbc",
    "Tile_30576565_14_dyn_s_MPSglu_3-png_patch_1_0_s_MPSglu_3_png.rf.25f00e9c26638333872bfe5e5c4c396c.jpg": "d1a1c658a516e9cf49f58b35c49ea2198d2522b4fb9cc73474b6ce867a6f83d3",
    "Tile_30576663_21_dyn_s_MPSglu_3-png_patch_0_1_s_MPSglu_3_png.rf.9cd935dbea74c1585c217708ce690f86.jpg": "0a64f8a70b2d8a73c3a17734d090ec3c1a474e9a6025bcc3be4660999c0895b4",
    "Tile_30576746_27_dyn_s_MPSglu_3-png_patch_1_1_s_MPSglu_3_png.rf.bb86112b42e61e18a2d3698a6992fe88.jpg": "d85f7944b37358abb252f7cf76d77304de15d859f80ab4cec89bdab32ae005f7",
    "Tile_30576761_28_dyn_s_MPSglu_3-png_patch_1_0_s_MPSglu_3_png.rf.dc1e3653517457027b8ebe5e39e0be5d.jpg": "776555ff9672ebb950e9009946bf82e9e1b846232adba76964194c6326bd1c0c",
    "Tile_30576997_45_dyn_s_MPSglu_3-png_patch_0_1_s_MPSglu_3_png.rf.4eaac94cd13eef1950cd5bc57e31d0a9.jpg": "454a19d0a919accd8e05beacb688bb3d51e2b36b55cb71def6cee1e572ffb821",
    "YOLO26_1024_test.json": "f9b1f2848bbed6c26aef4d82d5ccf361e9071af8e0959da5d7b2374daa6a2a3e",
    "YOLOv11_1024_test.json": "23cf5a887000613374fb64df900dc0de74739114c6c7a1a066e78d4b896267ae",
    "gt_1024.json": "953de5c99fed485a0210cfe1df4174adf9dae9c58008cf7be5b071a142699014",
    "Detectron2_1024_test.json": "61609e3f0252787cfeb7233dbcaea385fba194ae8769be1c6753cbdb6f70fa7c",
    "SAM3_1024_test.json": "6fd2e1ddfa1c56e6f206b61b5a602be9164c844cf81e5b60c67585f456905e4b",
    "U-Net_1024_test.json": "97b37295d1474868cd04a5dbf10fbf6b8f35aa52efb0d83efe2ecdcf60d354aa",
}


def verify_inputs(data):
    for name, expected in INPUTS.items():
        f = data / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Missing or changed test input {f}. Use the original team package."
            )


def prepare(archive, data):
    """Read the exact pinned files only. Ignore training and validation inputs."""
    data.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as z:
        for m in z:
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name not in INPUTS:
                continue
            if name.endswith(".jpg") and "/test/" not in m.name:
                continue
            b = z.extractfile(m).read()
            if hashlib.sha256(b).hexdigest() != INPUTS[name]:
                continue
            (data / name).write_bytes(b)


# Matching, exact polygon projection and cyclic fragment intervals

YOLO_MODELS = ["YOLO26", "YOLOv11"]
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def band(m):
    u = m.astype("uint8")
    return cv2.dilate(u, K) != cv2.erode(u, K)


def match(gt, predictions):
    gb = band(gt)
    scores = []
    for m in predictions:
        b = band(m)
        scores.append(float((b & gb).sum() / (b | gb).sum()))
    if not scores:
        return np.zeros_like(gt, dtype=int), None, 0, None
    index = int(np.argmax(scores))
    n, lab = cv2.connectedComponents(predictions[index].astype("uint8"), connectivity=8)
    kept = np.zeros_like(lab)
    ids = sorted(range(1, n), key=lambda i: -(lab == i).sum().item())
    num = 0
    for i in ids:
        if (band(lab == i) & gb).any():
            num += 1
            kept[lab == i] = num
    return kept, scores[index], n - 1, index


class Ring:
    def __init__(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        p = p[np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) > 1e-9]
        assert len(p) >= 3
        self.p = p
        self.v = np.roll(p, -1, axis=0) - p
        self.ds = np.linalg.norm(self.v, axis=1)
        self.u = self.v / self.ds[:, None]
        self.s = np.r_[0, self.ds.cumsum()]
        self.L = self.s[-1]

    def xy(self, s):
        s = np.asarray(s) % self.L
        j = np.minimum(np.searchsorted(self.s, s, side="right") - 1, len(self.p) - 1)
        return self.p[j] + self.u[j] * (s - self.s[j])[..., None]

    def project(self, xy):
        d2 = np.full(len(xy), np.inf)
        pos = np.zeros(len(xy))
        for p, u, L, s in zip(self.p, self.u, self.ds, self.s):
            dx = xy[:, 0] - p[0]
            dy = xy[:, 1] - p[1]
            t = np.clip(dx * u[0] + dy * u[1], 0, L)
            q = (dx - t * u[0]) ** 2 + (dy - t * u[1]) ** 2
            take = q < d2
            pos[take] = s + t[take]
            d2[take] = q[take]
        return pos % self.L, np.sqrt(d2)

    def path(self, a, b):
        t = (self.s[:-1] - a) % self.L
        ix = np.where((t > 1e-7) & (t < (b - a) % self.L - 1e-7))[0]
        return np.vstack([self.xy(a), self.p[ix[np.argsort(t[ix])]], self.xy(b)])


def supported(t, c, which):
    # Require the same component in every successive 2 px bin over the flank.
    return all(np.any((t >= k) & (t < k + 2) & (c == which)) for k in (1, 3, 5))


def intervals(ring, lab, radius=12, projection=None):
    if lab.max() < 2:
        return []
    yy, xx = np.nonzero(lab)
    xy = np.column_stack((xx, yy)) + 0.5
    c = lab[yy, xx]
    s, d = ring.project(xy) if projection is None else projection
    idx = np.where(d <= radius)[0]
    if not len(idx):
        return []
    # Tied projections at a polygon vertex use the closest observed pixel.
    order = idx[np.lexsort((d[idx], s[idx].round(8)))]
    j = order[np.r_[True, np.diff(s[order].round(8)) != 0]]
    ss = s[j]
    out = []
    for k in np.flatnonzero((np.roll(ss, -1) - ss) % ring.L >= 2 - 1e-8):
        i, h = j[k], j[(k + 1) % len(j)]
        if c[i] == c[h]:
            continue
        a, b = s[i], s[h]
        path = ring.path(a, b)
        pts = np.vstack([path, xy[[i, h]]])
        edge = float(np.min(np.minimum(pts, np.array(lab.shape[::-1]) - pts)))
        arc = float((b - a) % ring.L)
        chord = math.dist(*xy[[i, h]])
        ref = math.dist(path[0], path[-1])
        reasons = []
        if edge <= 5:
            reasons.append("edge")
        if arc > 50:
            reasons.append("long")
        if not (
            supported((a - s[idx]) % ring.L, c[idx], c[i])
            and supported((s[idx] - b) % ring.L, c[idx], c[h])
        ):
            reasons.append("weak_flank")
        out.append(
            dict(
                left=int(c[i]),
                right=int(c[h]),
                x1=xy[i, 0],
                y1=xy[i, 1],
                x2=xy[h, 0],
                y2=xy[h, 1],
                s1=a,
                s2=b,
                ref_x1=path[0, 0],
                ref_y1=path[0, 1],
                ref_x2=path[-1, 0],
                ref_y2=path[-1, 1],
                chord_px=chord,
                arc_px=arc,
                ref_chord_px=ref,
                offset1_px=d[i],
                offset2_px=d[h],
                edge_px=edge,
                screening="+".join(reasons) or "pass",
            )
        )
    return out


def stable(ring, g, others):
    def delta(s, t):
        q = abs(s - t)
        return min(q, ring.L - q)

    return any(
        o["left"] == g["left"]
        and o["right"] == g["right"]
        and o["screening"] == "pass"
        and max(delta(o[k], g[k]) for k in ("s1", "s2")) <= 2
        and max(abs(o[k] - g[k]) for k in ("arc_px", "chord_px")) <= 2
        for o in others
    )


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(src, dest, render=None):
    src = Path(src)
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    gt = json.loads((src / "gt_1024.json").read_bytes())
    images = {i["id"]: i["file_name"] for i in gt["images"]}
    refs = {
        (r["model"], int(r["annotation_id"])): r
        for r in csv.DictReader(
            (src / "11_boundary_continuity_per_instance.csv").open()
        )
        if r["resolution"] == "1024" and r["class"] == "OM"
    }
    findings = []
    summary = []
    variants = []
    for model in YOLO_MODELS:
        preds = json.loads((src / (model + "_1024_test.json")).read_bytes())
        for ann in gt["annotations"]:
            if ann["category_id"] != 2:
                continue
            a = ann["id"]
            i = ann["image_id"]
            ref = refs[model, a]
            assert len(ann["segmentation"]) == 1 and int(ref["image_id"]) == i
            target = coco.decode(
                coco.merge(coco.frPyObjects(ann["segmentation"], 1024, 1024))
            )
            candidates = [
                (k, p)
                for k, p in enumerate(preds)
                if p["category_id"] == 2 and p["image_id"] == i and p["score"] >= 0.5
            ]
            labels, biou, n, j = match(
                target, [coco.decode(p["segmentation"]) for k, p in candidates]
            )
            count = int(labels.max())
            assert count == int(ref["n_membrane_components"]) and n == int(
                ref["n_prediction_components"]
            ), (model, a, count, n, ref)
            if biou is not None:
                assert abs(float(ref["match_boundary_iou"]) - biou) < 1e-7
            base = dict(
                model=model,
                image_id=i,
                annotation_id=a,
                file=images[i],
                prediction_index=candidates[j][0] if j is not None else "",
                components=count,
            )
            summary.append(dict(**base, boundary_iou=biou, raw_components=n))
            if count < 2:
                continue
            ring = Ring(ann["segmentation"][0])
            y, x = np.nonzero(labels)
            projection = ring.project(np.column_stack((x, y)) + 0.5)
            runs = {r: intervals(ring, labels, r, projection) for r in [8, 12, 16]}
            for r, vals in runs.items():
                for g in vals:
                    variants.append(dict(**base, radius=r, **g))
            for k, g in enumerate(runs[12], 1):
                key = f"{model}-{a}-{k}"
                row = dict(
                    key=key,
                    **base,
                    **g,
                    stable8=stable(ring, g, runs[8]),
                    stable16=stable(ring, g, runs[16]),
                )
                findings.append(row)
                if render and g["screening"] == "pass":
                    render(src, dest, ring, labels, row)
    assert len(summary) == 114
    write(dest / "instances.csv", summary)
    write(dest / "intervals.csv", findings)
    write(dest / "sensitivity.csv", variants)


# Local overlays for the review file


def render(src, dest, ring, labels, g):
    folder = dest / "images"
    folder.mkdir(exist_ok=True)
    im = Image.open(src / g["file"]).convert("RGB")
    a = np.array([g["x1"], g["y1"]])
    b = np.array([g["x2"], g["y2"]])
    center = np.clip(np.floor((a + b) / 2).astype(int), 56, 968)
    lo = center - 56
    box = (*lo, *(lo + 112))

    def crop(img):
        return img.crop(box).resize((448, 448), Image.Resampling.NEAREST)

    raw = crop(im)
    raw.save(folder / (g["key"] + "-raw.png"))
    m = np.zeros((*labels.shape, 4), dtype="uint8")
    m[labels > 0] = (161, 158, 255, 145)
    m[labels == g["left"]] = (0, 216, 230, 165)
    m[labels == g["right"]] = (255, 159, 40, 165)
    overlay = Image.alpha_composite(
        raw.convert("RGBA"), crop(Image.fromarray(m))
    ).convert("RGB")
    d = ImageDraw.Draw(overlay)

    def point(p):
        return tuple(np.floor((np.array(p) - lo) * 4).astype(int).tolist())

    def line(path, color, w):
        d.line([point(p) for p in path], fill=color, width=w)

    line([*ring.p, ring.p[0]], "white", 2)
    line([a, b], "black", 6)
    line([a, b], "#ffe458", 3)
    path = ring.path(g["s1"], g["s2"])
    for p, q in [(a, path[0]), (b, path[-1])]:
        line([p, q], "white", 2)
    line(path, "#ff42bc", 3)
    for p in [a, b]:
        x, y = point(p)
        d.ellipse(
            (x - 6, y - 6, x + 6, y + 6), fill="#ffe458", outline="black", width=2
        )
    overlay.save(folder / (g["key"] + ".png"))
    context = im.copy()
    d = ImageDraw.Draw(context)
    d.rectangle(box, outline="#ffe458", width=4)
    context.resize((512, 512)).save(folder / (g["key"] + "-field.jpg"), quality=93)


# Legacy geometric zones and cyclic deduplication


def zone(r, s, length, width=1024):
    # Equal-arclength samples avoid weighting densely traced corners more heavily.
    if np.minimum(r.p, width - r.p).min() <= 5:
        return "clipped_unknown", "", ""
    samples = r.xy(np.arange(1024) * r.L / 1024)
    vals, basis = np.linalg.eigh(np.cov(samples.T))
    axis = basis[:, -1]
    ends = r.p @ axis
    t = (r.xy(s + length / 2) @ axis - ends.min()) / np.ptp(ends)
    depth = min(t, 1 - t)
    return (
        ("end" if depth <= 0.2 else "middle"),
        round(float(depth), 5),
        round(float(np.sqrt(vals[1] / vals[0])), 3),
    )


def overlaps(a, b, c, d, L):
    # Half-open cyclic intervals. Shared endpoints alone are not overlap.
    return (
        (b - a) % L > 0
        and (d - c) % L > 0
        and ((a - c) % L < (d - c) % L or (c - a) % L < (b - a) % L)
    )


# Observable perimeter and normalized positions

RADII = (8, 12, 16)
NM = 4.256


def visible(r, width=1024, border=5):
    """Liang-Barsky clipping in arclength units. Drop collinear border edges."""
    lo = np.zeros(len(r.ds))
    hi = r.ds.copy()
    for p, u in zip(r.p.T, r.u.T):
        parallel = np.abs(u) < 1e-14
        hi[parallel & ((p <= border) | (p >= width - border))] = 0
        v = np.where(parallel, 1, u)
        a, b = (border - p) / v, (width - border - p) / v
        lo = np.maximum(lo, np.where(parallel, 0, np.minimum(a, b)))
        hi = np.minimum(hi, np.where(parallel, r.ds, np.maximum(a, b)))
    ok = (hi - lo) > 1e-9
    return np.column_stack((r.s[:-1] + lo, r.s[:-1] + hi))[ok]


def length(parts):
    return float((parts[:, 1] - parts[:, 0]).sum())


def merged_length(start, end):
    valid = end > start
    if not valid.any():
        return 0.0
    start, end = start[valid], end[valid]
    o = np.argsort(start)
    running = np.maximum.accumulate(end[o])
    return float(
        (running - np.maximum(start[o], np.r_[-np.inf, running[:-1]])).clip(min=0).sum()
    )


def covered(r, parts, points, radii=RADII):
    """Solve line/disk intersections exactly on every visible piece."""
    total = np.zeros(len(radii))
    if not len(points) or not len(parts):
        return total
    tree = cKDTree(points)
    for a, b in parts:
        j = np.searchsorted(r.s, (a + b) * 0.5, side="right") - 1
        mid = r.p[j] + r.u[j] * ((a + b) * 0.5 - r.s[j])
        half = (b - a) * 0.5
        ix = tree.query_ball_point(mid, half + max(radii) + 1e-9)
        if not ix:
            continue
        delta = points[ix] - mid
        t = delta @ r.u[j]
        d2 = (delta[:, 0] * r.u[j, 1] - delta[:, 1] * r.u[j, 0]) ** 2
        for k, radius in enumerate(radii):
            extent = np.sqrt(np.maximum(0, radius**2 - d2))
            total[k] += merged_length(
                np.maximum(-half, t - extent), np.minimum(half, t + extent)
            )
    return total


def evaluate(r, parts, points, radii=RADII):
    obs = length(parts)
    if obs <= 0:
        return None
    cov = covered(r, parts, points, radii)
    assert np.all(cov <= obs + 1e-6)
    missing = (obs - cov).clip(min=0)
    missing[missing < 1e-8] = 0
    return missing, missing / obs * 100


def dense_check(r, parts, points, step=0.125):
    """Midpoint quadrature with a separate distance query and no disk intersection math."""
    if not len(parts):
        return None
    if not len(points):
        return np.full(3, 100.0)
    a, b = parts.T
    count = np.ceil((b - a) / step).astype(int)
    scales = (b - a) / count
    weights = np.repeat(scales, count)
    s = (
        np.repeat(a, count)
        + (np.arange(sum(count)) + 0.5 - np.repeat(np.cumsum(count) - count, count))
        * weights
    )
    d = cKDTree(points).query(r.xy(s))[0]
    return np.array(
        [weights[d > radius].sum() * 100 / length(parts) for radius in RADII]
    )


def frame_position(r, parts, s):
    if not len(parts) or not np.any((parts[:, 0] <= s) & (s <= parts[:, 1])):
        return ""
    ends = parts.ravel()
    xy = np.round(r.xy(ends), 8)
    anchor = ends[np.lexsort((xy[:, 0], xy[:, 1]))[0]]
    clockwise = np.sum(r.p[:, 0] * r.v[:, 1] - r.p[:, 1] * r.v[:, 0]) > 0

    def cum(x):
        return (np.clip(x, parts[:, 0], parts[:, 1]) - parts[:, 0]).sum()

    pos = ((cum(s) - cum(anchor)) * (1 if clockwise else -1) / length(parts)) % 1
    return 0.0 if abs(pos - 1) < 1e-10 else float(pos)


def locate(r, parts, mid, width=1024, border=5):
    s = mid % r.L
    x, y = r.xy(s)
    loc = dict(
        mid_x_px=x,
        mid_y_px=y,
        observable_arc_pos=frame_position(r, parts, s),
        location_status="clipped_unknown",
        projected_zone="unknown",
        axis_ratio_22="",
        pole_arc_fraction="",
        pole_over_perimeter="",
        pole_distance_nm="",
        side_length_nm="",
        pole_x_px="",
        pole_y_px="",
    )
    if np.minimum(r.p, width - r.p).min() <= border + 1e-9:
        return loc
    # Exact arclength-weighted first and second moments on polygon edges.
    midpoints = r.p + 0.5 * r.v
    w = r.ds / r.L
    center = w @ midpoints
    q = midpoints - center
    cov = q.T @ (q * w[:, None]) + r.v.T @ (r.v * w[:, None]) / 12
    vals, vec = np.linalg.eigh(cov)
    ratio = np.sqrt(vals[-1] / vals[0])
    loc.update(axis_ratio_22=ratio, location_status="round_ambiguous")
    if ratio < 1.25:
        return loc
    loc["location_status"] = "axis_ambiguous"
    signed = (r.p - center) @ vec[:, 0]
    signed[abs(signed) < 1e-9] = 0
    nxt = np.roll(signed, -1)
    cuts = list(r.s[:-1][signed == 0])
    for j in np.flatnonzero(signed * nxt < 0):
        cuts.append(r.s[j] + r.ds[j] * signed[j] / (signed[j] - nxt[j]))
    if len(cuts) != 2 or np.any((signed == 0) & (nxt == 0)):
        return loc
    p1, p2 = sorted(cuts)
    if p1 <= s < p2:
        a, b = p1, p2
    else:
        a, b = p2, p1 + r.L
        if s < p1:
            s += r.L
    near = a if s - a <= b - s else b
    dist = abs(s - near)
    pole = r.xy(near)
    ends = (r.p - center) @ vec[:, 1]
    t = ((np.array([x, y]) - center) @ vec[:, 1] - min(ends)) / np.ptp(ends)
    loc.update(
        location_status="eligible",
        projected_zone="end" if min(t, 1 - t) <= 0.2 else "middle",
        pole_arc_fraction=dist / (b - a),
        pole_over_perimeter=dist / length(parts),
        pole_distance_nm=dist * NM,
        side_length_nm=(b - a) * NM,
        pole_x_px=pole[0],
        pole_y_px=pole[1],
    )
    return loc


# All 285 model and reference comparisons

MODELS = ["YOLO26", "YOLOv11", "U-Net", "Detectron2", "SAM3"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(rows):
    table = []
    for m in MODELS:
        for medium in ["All", "R2A", "MOPS-glucose"]:
            group = [
                r
                for r in rows
                if r["model"] == m and (medium == "All" or r["medium"] == medium)
            ]
            valid = [r for r in group if r["observable_perimeter_px"] > 0]
            good = [r for r in valid if r["components"]]
            out = dict(
                model=m,
                medium=medium,
                total=len(group),
                eligible=len(valid),
                no_match=sum(r["status"] == "unmatched" for r in valid),
                no_associated=sum(r["status"] == "no_associated" for r in valid),
                clipped=sum(r["frame_touch"] for r in valid),
            )
            for radius in RADII:
                k = f"missing_pct_{radius}"
                vals = [r[k] for r in valid]
                out[f"mean_{radius}"] = np.mean(vals)
                out[f"median_{radius}"] = np.median(vals)
                out[f"associated_mean_{radius}"] = (
                    np.mean([r[k] for r in good]) if good else ""
                )
                out[f"pooled_{radius}"] = np.average(
                    vals, weights=[r["observable_perimeter_px"] for r in valid]
                )
            table.append(out)
    return table


def measure_coverage(data, dest):
    gt = json.loads((data / "gt_1024.json").read_bytes())
    images = {i["id"]: i["file_name"] for i in gt["images"]}
    ann = {a["id"]: a for a in gt["annotations"] if a["category_id"] == 2}
    assert len(ann) == 57
    refs = {
        (r["model"], int(r["annotation_id"])): r
        for r in read(data / "11_boundary_continuity_per_instance.csv")
        if r["class"] == "OM" and r["resolution"] == "1024"
    }
    allrows = []
    for model in MODELS:
        preds = json.loads((data / (model + "_1024_test.json")).read_bytes())
        for aid, g in ann.items():
            i = g["image_id"]
            ref = refs[model, aid]
            assert len(g["segmentation"]) == 1 and i == int(ref["image_id"])
            r = Ring(g["segmentation"][0])
            parts = visible(r)
            obs = length(parts)
            target = coco.decode(
                coco.merge(coco.frPyObjects(g["segmentation"], 1024, 1024))
            )
            candidates = [
                (k, p)
                for k, p in enumerate(preds)
                if p["image_id"] == i and p["category_id"] == 2 and p["score"] >= 0.5
            ]
            lab, biou, n, j = match(
                target, [coco.decode(p["segmentation"]) for _, p in candidates]
            )
            count = int(lab.max())
            assert count == int(ref["n_membrane_components"]) and n == int(
                ref["n_prediction_components"]
            ), (model, aid, count, n)
            assert (j is None) == (ref["matched"] == "False")
            if j is not None:
                assert abs(biou - float(ref["match_boundary_iou"])) < 1e-7
            m = (lab > 0).astype(np.uint8)
            y, x = np.nonzero(m - cv2.erode(m, np.ones((3, 3), "uint8")))
            pts = np.column_stack((x, y)) + 0.5
            pts = pts[np.minimum(pts, 1024 - pts).min(axis=1) > 5]
            status = (
                "unmatched"
                if j is None
                else "no_associated"
                if count == 0
                else "single"
                if count == 1
                else "fragmented"
            )
            row = dict(
                model=model,
                medium="R2A" if "_R2A_" in images[i] else "MOPS-glucose",
                image_id=i,
                annotation_id=aid,
                file=images[i],
                components=count,
                status=status,
                prediction_index=candidates[j][0] if j is not None else "",
                frame_touch=bool(np.minimum(r.p, 1024 - r.p).min() <= 5),
                full_perimeter_px=r.L,
                excluded_px=r.L - obs,
                observable_perimeter_px=obs,
                observable_perimeter_nm=obs * NM,
                rim_pixels=len(pts),
            )
            metrics = evaluate(r, parts, pts)
            check = dense_check(r, parts, pts)
            for k, radius in enumerate(RADII):
                row[f"missing_pct_{radius}"] = metrics[1][k] if metrics else ""
                row[f"missing_nm_{radius}"] = metrics[0][k] * NM if metrics else ""
                row[f"check_pct_{radius}"] = check[k] if metrics else ""
            if metrics:
                assert np.all(np.diff(metrics[1]) <= 1e-7)
                assert count or np.allclose(metrics[1], 100)
            row["missing_membrane_pct"] = row["missing_pct_12"]
            allrows.append(row)
        print("Verified", model, flush=True)
    assert len(allrows) == 285
    write(dest / "perimeter.csv", allrows)
    summary = summarize(allrows)
    write(dest / "severity_summary.csv", summary)
    lookup = {(r["model"], r["annotation_id"]): r for r in allrows}
    extra = []
    for row in read(dest / "intervals.csv"):
        if row["screening"] != "pass":
            continue
        aid = int(row["annotation_id"])
        r = Ring(ann[aid]["segmentation"][0])
        info = locate(r, visible(r), float(row["s1"]) + float(row["arc_px"]) / 2)
        rec = lookup[row["model"], aid]
        assert int(row["prediction_index"]) == rec["prediction_index"]
        extra.append(
            dict(
                key=row["key"],
                **info,
                **{
                    k: rec[k]
                    for k in (
                        "medium",
                        "observable_perimeter_nm",
                        "missing_pct_8",
                        "missing_pct_12",
                        "missing_pct_16",
                        "missing_membrane_pct",
                    )
                },
            )
        )
    write(dest / "locations.csv", extra)
    errors = [
        abs(r[f"missing_pct_{k}"] - r[f"check_pct_{k}"])
        for r in allrows
        if r["observable_perimeter_px"] > 0
        for k in RADII
    ]
    print(
        "Dense comparisons",
        len(errors),
        "max pp",
        max(errors),
        "mean pp",
        np.mean(errors),
    )
    for r in summary:
        print(
            r["model"],
            r["medium"],
            r["eligible"],
            r["no_match"],
            r["no_associated"],
            *[
                round(r[k], 3)
                for k in (
                    "mean_8",
                    "mean_12",
                    "mean_16",
                    "median_12",
                    "associated_mean_12",
                )
            ],
        )


# Cross-model bridging on the same short intervals


def check_bridges(data, dest):
    ann = {
        a["id"]: a
        for a in json.loads((data / "gt_1024.json").read_bytes())["annotations"]
    }
    rows = list(csv.DictReader((dest / "intervals.csv").open()))

    @lru_cache(None)
    def predictions(model):
        return json.loads((data / (model + "_1024_test.json")).read_bytes())

    @lru_cache(None)
    def project(a, model):
        g = ann[a]
        gt = coco.decode(coco.merge(coco.frPyObjects(g["segmentation"], 1024, 1024)))
        r = Ring(g["segmentation"][0])
        preds = [
            p
            for p in predictions(model)
            if p["image_id"] == g["image_id"]
            and p["category_id"] == 2
            and p["score"] >= 0.5
        ]
        masks = [coco.decode(p["segmentation"]) for p in preds]
        labels, biou, n, index = match(gt, masks)

        def proj(m, edge):
            m = m.astype("uint8")
            if edge:
                m = m - cv2.erode(m, np.ones((3, 3), "uint8"))
            y, x = np.nonzero(m)
            s, d = r.project(np.column_stack([x, y]) + 0.5)
            return x, y, s, d

        if model.startswith("YOLO"):
            return (
                r,
                [proj(m, False) for j, m in enumerate(masks) if j != index],
                preds[index]["score"],
            )
        return r, [proj(labels > 0, True)], biou

    def score(r, q, s1, length, radius):
        x, y, s, d = q
        u = (s - s1 + 4) % r.L - 4
        take = (d <= radius) & (u >= -4) & (u <= length + 4)
        x, y, u = x[take], y[take], u[take]
        n = math.ceil(length)
        bins = np.linspace(0, length, n + 1)
        coverage = np.mean(np.histogram(u, bins)[0] > 0)
        m = np.zeros((1024, 1024), np.uint8)
        m[y, x] = 1
        _, lab = cv2.connectedComponents(m, connectivity=8)
        ids = lab[y, x]
        bridge = bool(set(ids[u <= -1]) & set(ids[u >= length + 1]))
        return round(coverage * 100), int(bridge), int(np.sum((u > 0) & (u < length)))

    out = []
    for row in rows:
        if row["screening"] != "pass":
            continue
        a = int(row["annotation_id"])
        s1 = float(row["s1"])
        length = float(row["arc_px"])
        summary = dict(key=row["key"])
        for k in ["chord", "ref_chord", "arc"]:
            summary[k + "_nm"] = round(4.256 * float(row[k + "_px"]), 2)
        r, qs, conf = project(a, row["model"])
        summary["yolo_score"] = round(conf, 4)
        summary["other_yolo_mask_pixels"] = sum(
            score(r, q, s1, length, 12)[2] for q in qs
        )
        for model in ["SAM3", "U-Net", "Detectron2"]:
            r, qs, b = project(a, model)
            for radius in [8, 12, 16] if model == "SAM3" else [12]:
                c, bridge, _ = score(r, qs[0], s1, length, radius)
                summary[model + "_pct_" + str(radius)] = c
                summary[model + "_path_" + str(radius)] = bridge
        summary["zone"], summary["depth_fraction"], summary["axis_ratio"] = zone(
            r, s1, length
        )
        summary["perimeter_px"] = float(r.L)
        out.append(summary)
    write(dest / "model_checks.csv", out)
    gt = json.loads((data / "gt_1024.json").read_bytes())
    images = {i["id"]: i["file_name"] for i in gt["images"]}

    def medium(i):
        name = images[i]
        assert ("_MPSglu_" in name) != ("_R2A_" in name)
        return "MOPS-glucose" if "_MPSglu_" in name else "R2A"

    base = [
        x
        for x in csv.DictReader(
            (data / "11_boundary_continuity_per_instance.csv").open()
        )
        if x["resolution"] == "1024" and x["class"] == "OM"
    ]
    stats = []
    for model in ["YOLO26", "YOLOv11", "U-Net", "Detectron2", "SAM3"]:
        for label in ["R2A", "MOPS-glucose"]:
            subset = [
                x
                for x in base
                if x["model"] == model and medium(int(x["image_id"])) == label
            ]
            n = len(subset)
            assert (
                n
                == len({x["annotation_id"] for x in subset})
                == (47 if label == "R2A" else 10)
            )
            ok = sum(int(x["n_membrane_components"]) == 1 for x in subset)
            stats.append(
                dict(
                    model=model,
                    medium=label,
                    continuous=ok,
                    total=n,
                    percent=round(100 * ok / n, 2),
                )
            )
    write(dest / "continuity.csv", stats)


# Retain full exclusion records and prepare the demonstration subset


def choose(rows):
    selected = []
    log = []
    for r in rows:
        if r["screening"] != "pass":
            continue
        reason = "include"
        if "False" in (r["stable8"], r["stable16"]):
            reason = "radius sensitive"
        elif float(r["edge_px"]) <= 12:
            reason = "within 12 px of frame"
        elif min(float(r["arc_px"]), float(r["chord_px"])) < 5:
            reason = "under 5 px"
        elif any(
            s["annotation_id"] == r["annotation_id"]
            and overlaps(
                float(r["s1"]),
                float(r["s2"]),
                float(s["s1"]),
                float(s["s2"]),
                float(r["perimeter_px"]),
            )
            for s in selected
        ):
            reason = "overlaps retained interval"
        r["review"] = reason
        r["offset_flag"] = max(float(r["offset1_px"]), float(r["offset2_px"])) > 5
        log.append(r)
        if reason == "include":
            selected.append(r)
    return selected, log


def select_intervals(dest):
    rows = list(csv.DictReader((dest / "intervals.csv").open()))
    extra = {
        r.pop("key"): r for r in csv.DictReader((dest / "model_checks.csv").open())
    }
    positions = {
        r.pop("key"): r for r in csv.DictReader((dest / "locations.csv").open())
    }
    for row in rows:
        if row["screening"] == "pass":
            row.update(extra[row["key"]])
            row.update(positions[row["key"]])
            row["zone_v21"] = row["zone"]
            row["zone"] = (
                row["projected_zone"]
                if row["location_status"] == "eligible"
                else row["location_status"]
            )
    long = [
        dict(**r, arc_nm=round(4.256 * float(r["arc_px"]), 2))
        for r in rows
        if r["screening"] == "long"
    ]
    write(dest / "long_intervals.csv", long)
    sel, log = choose(rows)
    assert (len(sel), len(log), len(long)) == (13, 20, 18)
    write(dest / "measurements.csv", sel)
    write(dest / "review.csv", log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        type=Path,
        help="Working directory outside the repository. Contains data/ and generated tables.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Original TileBac_Hackathon_Package.tar.gz. Otherwise use the prepared data folder.",
    )
    args = parser.parse_args()
    inputs = args.run / "data"
    dest = args.run / "tables"
    if args.archive:
        prepare(args.archive, inputs)
    verify_inputs(inputs)
    analyze(inputs, dest, render=render)
    check_bridges(inputs, dest)
    measure_coverage(inputs, dest)
    select_intervals(dest)
    print("Measurement tables written to", dest)


if __name__ == "__main__":
    main()
