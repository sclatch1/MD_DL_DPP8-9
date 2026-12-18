"""Save trained attributions and score independent resets in memory."""

from functools import partial

from src.cli.run_interpretability import common_parser, run_pipeline
from src.interpretability.layer_randomization import load_images
from src.interpretability.sanity_config import METHODS


def load_shards(directory, split, *, start, end):
    """Select physical shard numbers before opening any image files."""
    if start is None and end is None:
        yield from load_images(directory, split)
        return

    for shard in sorted(directory.rglob(f'{split}_shard_*_of_*')):
        if not shard.is_dir():
            continue
        # Use a half-open range so adjacent jobs can share a shard boundary.
        index = int(shard.name.split('_')[2])
        if (start is None or index >= start) and (end is None or index < end):
            yield from load_images(shard, split)


def main(argv=None):
    parser = common_parser(__doc__, split='val', limit=0)
    parser.set_defaults(save_attributions=False)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--shard-start', type=int, help='First physical shard (inclusive)')
    parser.add_argument('--shard-end', type=int, help='Stop before this physical shard')

    args = parser.parse_args(argv)
    args.methods = tuple(dict.fromkeys(args.methods))
    loader = partial(load_shards, start=args.shard_start, end=args.shard_end)
    run_pipeline(args, loader)
