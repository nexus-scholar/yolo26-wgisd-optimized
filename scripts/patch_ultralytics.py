"""Patch installed Ultralytics with custom modules for WGISD experiments.

This script is idempotent and creates one-time .bak backups before edits.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import ultralytics

BLOCK_MARKER_START = "# --- GRAPE-MOBILE-YOLO MODULES START ---"
BLOCK_MARKER_END = "# --- GRAPE-MOBILE-YOLO MODULES END ---"

INIT_MARKER_START = "# --- GRAPE-MOBILE-YOLO EXPORTS START ---"
INIT_MARKER_END = "# --- GRAPE-MOBILE-YOLO EXPORTS END ---"

TASKS_IMPORT_LINE = "from ultralytics.nn.modules.block import CARAFE, MobileMQA, UIB"
TASKS_BASE_INSERT = "            UIB,\n            MobileMQA,\n            CARAFE,\n"

CUSTOM_BLOCK = f"""
{BLOCK_MARKER_START}
class UIB(nn.Module):
    \"\"\"Universal Inverted Bottleneck inspired by MobileNet-style blocks.\"\"\"

    def __init__(self, c1, c2, expand_ratio=4, b1=True, b2=True, k1=3, k2=3, stride=1):
        super().__init__()
        self.use_res = c1 == c2 and stride == 1
        mid_channels = int(c1 * expand_ratio)
        layers = []

        # Optional depthwise spatial mixing before expansion.
        if b1:
            layers.append(Conv(c1, c1, k1, stride, g=c1))

        # Expansion.
        layers.append(Conv(c1, mid_channels, 1, 1))

        # Optional depthwise stage after expansion.
        if b2:
            dw_stride = stride if not b1 else 1
            layers.append(Conv(mid_channels, mid_channels, k2, dw_stride, g=mid_channels))
        elif stride > 1 and not b1:
            layers.append(nn.AvgPool2d(kernel_size=stride, stride=stride))

        # Projection.
        layers.append(Conv(mid_channels, c2, 1, 1, act=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        y = self.block(x)
        return x + y if self.use_res else y


class MobileMQA(nn.Module):
    \"\"\"Memory-lean multi-query attention with shared K/V heads.\"\"\"

    def __init__(self, c1, c2, num_heads=4):
        super().__init__()
        h = max(1, min(num_heads, c1))
        while h > 1 and c1 % h != 0:
            h -= 1
        self.num_heads = h
        self.head_dim = c1 // h

        self.q_proj = nn.Conv2d(c1, c1, 1, bias=False)
        self.k_proj = nn.Conv2d(c1, self.head_dim, 1, bias=False)
        self.v_proj = nn.Conv2d(c1, self.head_dim, 1, bias=False)
        self.o_proj = Conv(c1, c2, 1, 1, act=False)
        self.downsample = nn.AvgPool2d(2, 2)
        self.use_res = c1 == c2

    def _fallback_attention(self, q, k, v):
        scale = self.head_dim ** -0.5
        scores = (q @ k.transpose(-2, -1)) * scale
        attn = scores.softmax(dim=-1)
        return attn @ v

    def forward(self, x):
        b, c, h, w = x.shape

        q = self.q_proj(x).view(b, self.num_heads, self.head_dim, h * w).transpose(-1, -2)
        x_down = self.downsample(x)
        h2, w2 = x_down.shape[2:]
        k = self.k_proj(x_down).view(b, 1, self.head_dim, h2 * w2).transpose(-1, -2)
        v = self.v_proj(x_down).view(b, 1, self.head_dim, h2 * w2).transpose(-1, -2)
        k = k.expand(-1, self.num_heads, -1, -1)
        v = v.expand(-1, self.num_heads, -1, -1)

        if hasattr(F, "scaled_dot_product_attention") and not torch.onnx.is_in_onnx_export():
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            out = self._fallback_attention(q, k, v)

        out = out.transpose(-1, -2).contiguous().view(b, c, h, w)
        out = self.o_proj(out)
        return x + out if self.use_res else out


class CARAFE(nn.Module):
    \"\"\"Content-aware upsampling with dynamic reassembly kernels.\"\"\"

    def __init__(self, c1, c2, kernel_size=5, up_factor=2):
        super().__init__()
        self.up_factor = up_factor
        self.kernel_size = kernel_size

        hidden = max(1, c1 // 4)
        self.down = nn.Conv2d(c1, hidden, 1)
        self.encoder = nn.Conv2d(hidden, (up_factor**2) * (kernel_size**2), 3, 1, 1)
        self.out_proj = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()

    def forward(self, x):
        b, c, h, w = x.shape

        kernels = self.encoder(self.down(x))
        kernels = F.pixel_shuffle(kernels, self.up_factor)  # [B, K^2, H*up, W*up]
        kernels = F.softmax(kernels, dim=1)

        x_up = F.interpolate(x, scale_factor=self.up_factor, mode="nearest")
        h2, w2 = x_up.shape[2:]
        patches = F.unfold(x_up, kernel_size=self.kernel_size, padding=self.kernel_size // 2)
        patches = patches.view(b, c, self.kernel_size * self.kernel_size, h2, w2)

        out = (patches * kernels.unsqueeze(1)).sum(dim=2)
        return self.out_proj(out)
{BLOCK_MARKER_END}
""".lstrip()

INIT_BLOCK = f"""
{INIT_MARKER_START}
from .block import CARAFE, MobileMQA, UIB

__all__ = __all__ + ("CARAFE", "MobileMQA", "UIB")
{INIT_MARKER_END}
""".lstrip()


def backup_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".bak")


def ensure_backup(path: Path, dry_run: bool) -> bool:
    bak = backup_path(path)
    if bak.exists():
        return False
    if not dry_run:
        shutil.copy2(path, bak)
    return True


def patch_block_file(path: Path, dry_run: bool) -> tuple[bool, str]:
    text = path.read_text(encoding="utf-8")
    if BLOCK_MARKER_START in text:
        return False, "already contains custom module block"
    updated = text.rstrip() + "\n\n" + CUSTOM_BLOCK + "\n"
    if not dry_run:
        ensure_backup(path, dry_run=False)
        path.write_text(updated, encoding="utf-8")
    return True, "appended custom module definitions"


def patch_init_file(path: Path, dry_run: bool) -> tuple[bool, str]:
    text = path.read_text(encoding="utf-8")
    if INIT_MARKER_START in text:
        return False, "already exports custom modules"
    updated = text.rstrip() + "\n\n" + INIT_BLOCK + "\n"
    if not dry_run:
        ensure_backup(path, dry_run=False)
        path.write_text(updated, encoding="utf-8")
    return True, "appended exports to nn.modules package"


def patch_tasks_file(path: Path, dry_run: bool) -> tuple[bool, str]:
    text = path.read_text(encoding="utf-8")
    changed = False
    notes = []

    if TASKS_IMPORT_LINE not in text:
        anchor = "from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER, YAML, colorstr, emojis"
        if anchor not in text:
            raise RuntimeError(f"Could not find anchor import in {path}")
        text = text.replace(anchor, f"{TASKS_IMPORT_LINE}\n{anchor}", 1)
        changed = True
        notes.append("inserted custom module import line")

    base_insert_present = "            UIB,\n            MobileMQA,\n            CARAFE,\n" in text
    if not base_insert_present:
        old = "            A2C2f,\n        }\n    )"
        new = "            A2C2f,\n" + TASKS_BASE_INSERT + "        }\n    )"
        if old not in text:
            raise RuntimeError(f"Could not locate base_modules tail in {path}")
        text = text.replace(old, new, 1)
        changed = True
        notes.append("registered custom modules in base_modules")

    if changed and not dry_run:
        ensure_backup(path, dry_run=False)
        path.write_text(text, encoding="utf-8")

    if not changed:
        return False, "tasks.py already patched"
    return True, "; ".join(notes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inject custom WGISD modules into installed Ultralytics.")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing files.")
    args = parser.parse_args()

    ultra_dir = Path(ultralytics.__file__).resolve().parent
    block_file = ultra_dir / "nn" / "modules" / "block.py"
    init_file = ultra_dir / "nn" / "modules" / "__init__.py"
    tasks_file = ultra_dir / "nn" / "tasks.py"

    for path in (block_file, init_file, tasks_file):
        if not path.exists():
            print(f"ERROR: expected file not found: {path}")
            return 1

    print(f"Ultralytics path: {ultra_dir}")
    if args.dry_run:
        print("Running in dry-run mode (no files will be written).")

    try:
        changed_any = False
        for path in (block_file, init_file, tasks_file):
            ensure_backup(path, dry_run=args.dry_run)

        for path, patcher in (
            (block_file, patch_block_file),
            (init_file, patch_init_file),
            (tasks_file, patch_tasks_file),
        ):
            changed, note = patcher(path, dry_run=args.dry_run)
            changed_any = changed_any or changed
            status = "CHANGED" if changed else "SKIPPED"
            print(f"[{status}] {path.name}: {note}")

        if changed_any:
            print("SUCCESS: Ultralytics custom module patch completed.")
        else:
            print("No changes applied. Installation is already patched.")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: patch failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
