"""Combined observation-ASDF dedispersion and per-beam grouping command."""
import argparse


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', help='intensity observation ASDF')
    p.add_argument('--dedispersion-config', required=True, help='dedispersion YAML')
    p.add_argument('--grouper-config', required=True, help='grouper YAML')
    p.add_argument('-o', '--output', required=True, help='candidate ASDF output file')
    p.add_argument('--gpus', default='0', help='comma-separated visible CUDA device IDs (default: 0)')
    p.add_argument('--save-maps', action='store_true', help='save maps in <output-stem>_maps/')
    p.add_argument('--max-chunks', type=int, help='process the first N input chunks per real beam')
    p.add_argument('--overwrite', action='store_true', help='replace existing output products')
    p.add_argument('-v', '--verbose', action='store_true', help='detailed processing diagnostics')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        from .OfflineSearch import run_offline_search
        run_offline_search(args.input, args.dedispersion_config, args.grouper_config,
                           args.output, gpus=args.gpus, save_maps=args.save_maps,
                           max_chunks=args.max_chunks, overwrite=args.overwrite,
                           verbose=args.verbose)
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        if args.verbose:
            raise
        parser().exit(2, f'run_offline_search: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
