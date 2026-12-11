"""Package Python changes with an existing compatible PIRATE native build.

This validation helper reuses native binaries; it is not a source rebuild.
The normal source build remains the repository's pipmake/Makefile workflow.
"""
import argparse
from pathlib import Path
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel-dir', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    from pipmake.Builder import Builder
    files = {str(p.relative_to(root)) for p in (root/'pirate_frb').rglob('*.py')}
    files.update('pirate_frb/rpc/grpc/'+p.name for p in (root/'pirate_frb/rpc/grpc').glob('*.py'))
    files.update(str(p.relative_to(root)) for p in (root/'pirate_frb/tests/data').rglob('*') if p.is_file())
    files.update('pirate_frb/include/'+str(p.relative_to(root/'include'))
                 for p in (root/'include').rglob('*.hpp'))
    files.update(str(p.relative_to(root)) for p in (root/'pirate_frb').glob('pirate_pybind11*.so'))
    files.add('pirate_frb/lib/libpirate.so')
    args.wheel_dir.mkdir(parents=True, exist_ok=True)
    builder = Builder(str(args.wheel_dir))
    builder.filename_list = sorted(files)
    builder.list_filename = 'explicit prebuilt-runtime validation manifest'
    for path in builder.filename_list:
        if not (root/path).is_file():
            raise FileNotFoundError(path)
    builder.write_wheel(editable=False)
    print(builder.wheel_filename)


if __name__ == '__main__':
    main()
