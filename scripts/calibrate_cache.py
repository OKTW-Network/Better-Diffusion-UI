"""Print one architecture's entry for CALIBRATIONS in pipelines/cache.py; needs the model and a GPU.

cd backend && uv run python ../scripts/calibrate_cache.py krea2
"""

import argparse
import logging

from better_diffusion_ui import architectures, engine, models, schemas, settings


class _Reporter:
    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None

    def cancelled(self) -> bool:
        return False


def local_components(
    arch: str, variant: schemas.ArchitectureVariant | None = None, model: str | None = None
) -> dict[str, str]:
    info = architectures.ARCHITECTURES[arch]
    files = models.catalog().files
    picked = {}
    for slot in info.slots:
        if model is not None and slot is info.slots[0]:
            picked[slot.key] = model
            continue
        local = files.get(slot.folder, [])
        defaults = (variant.default_files.get(slot.key) if variant is not None else None) or slot.default_files
        other_defaults = {
            f
            for v in info.variants
            if variant is None or v.id != variant.id
            for f in v.default_files.get(slot.key, ())
            if f not in defaults
        }
        name = next((f for f in defaults if f in local), None)
        if name is None and slot.required:
            name = next((f for f in local if f not in other_defaults), None)
        if name is not None:
            picked[slot.key] = name
        elif slot.required:
            raise SystemExit(f"{arch}: no local file for {slot.label}")
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=architectures.ARCHITECTURES)
    parser.add_argument("--variant", help="variant id for architectures with variants (e.g. turbo)")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--model", help="file name to use instead of the default, e.g. one that predicts v")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("better_diffusion_ui.pipelines.calibration").setLevel(logging.INFO)

    info = architectures.ARCHITECTURES[args.arch]
    variant = architectures.resolve_variant(info, args.variant)
    params = models.GenerateParams(
        architecture=args.arch,
        variant=variant.id if variant is not None else None,
        components=local_components(args.arch, variant, args.model),
        prompt="-",
        sampler="Euler",
        width=args.size,
        height=args.size,
        steps=variant.default_steps if variant is not None else info.default_steps,
        cfg=variant.default_cfg if variant is not None else info.default_cfg,
    )
    s = settings.load().model_copy(update={"cpu_offload": "streaming"})  # fits any architecture; same outputs
    fitted = engine.calibrate(params, _Reporter(), s)
    rounded = lambda values: tuple(float(f"{v:.4g}") for v in values)
    print(f'"{args.arch}": Calibration(')
    for value in (
        rounded(fitted.poly),
        rounded(fitted.reach),
        rounded(fitted.power),
        tuple(map(rounded, fitted.drift)),
    ):
        print(f"    {value},")
    print("),")


if __name__ == "__main__":
    main()
