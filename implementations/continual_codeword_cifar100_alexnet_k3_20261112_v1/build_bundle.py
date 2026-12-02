"""Build a fresh bundle; existing archive/checksum files are never overwritten."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parent
NAME=ROOT.name


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest-only',action='store_true')
    parser.add_argument('--destination',type=Path)
    args=parser.parse_args()
    files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
           and p.name not in ('SOURCE_MANIFEST.json','SHA256SUMS','FILE_LIST.txt','LOCAL_RUNTIME_TESTS.json','TEST_RESULTS.txt')]
    manifest={'version':NAME,'files':{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    (ROOT/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    if args.manifest_only:return
    if args.destination is None:raise ValueError('--destination required')
    archive=args.destination/(NAME+'.tar.gz')
    checksum=args.destination/(NAME+'.tar.gz.sha256')
    if archive.exists() or checksum.exists():raise FileExistsError('Never overwrite existing delivery')
    all_files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('SHA256SUMS','FILE_LIST.txt')]
    (ROOT/'FILE_LIST.txt').write_text('\n'.join(p.relative_to(ROOT).as_posix() for p in all_files)+'\n',encoding='utf-8')
    all_files.append(ROOT/'FILE_LIST.txt')
    (ROOT/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in all_files),encoding='utf-8')
    all_files.append(ROOT/'SHA256SUMS')
    args.destination.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'x:gz') as tar:
        for path in all_files:tar.add(path,arcname=NAME+'/'+path.relative_to(ROOT).as_posix(),recursive=False)
    with checksum.open('x',encoding='utf-8') as f:f.write(sha(archive)+'  '+archive.name+'\n')
    print(archive,sha(archive))


if __name__=='__main__':main()
