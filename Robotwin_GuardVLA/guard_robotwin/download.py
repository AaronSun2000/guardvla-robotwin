"""Download one official legacy task, pin the resolved revision and verify schema."""
import argparse
import json
import shutil
import stat
import zipfile
from pathlib import Path

from .common import file_hash, write_json


def safe_extract(archive, destination):
    destination=Path(destination).resolve()
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        names=set()
        for member in z.infolist():
            path=(destination/member.filename).resolve()
            if not path.is_relative_to(destination) or member.filename in names or stat.S_ISLNK(member.external_attr>>16):
                raise ValueError('Unsafe or duplicate ZIP entry: '+member.filename)
            names.add(member.filename)
        z.extractall(destination)


def download(destination, revision='ee1626d'):
    from huggingface_hub import HfApi, hf_hub_download
    import h5py
    dest=Path(destination).resolve();dest.mkdir(parents=True,exist_ok=False)
    repo='TianxingChen/RoboTwin2.0';api=HfApi()
    # This official history ref predates the 2026 XPolicyLab/RGB replacement.
    info=api.dataset_info(repo,revision=revision,files_metadata=True)
    prefix='dataset/place_empty_cup/'
    candidates=[s for s in info.siblings if s.rfilename.startswith(prefix) and s.rfilename.endswith('.zip')
                and ('aloha' in s.rfilename.lower() and 'clean' in s.rfilename.lower() and 'random' not in s.rfilename.lower())]
    if len(candidates)!=1:
        listed=[s.rfilename for s in info.siblings if s.rfilename.startswith(prefix)]
        raise RuntimeError('Expected one legacy Aloha clean archive; inspect official file list: '+repr(listed))
    entry=candidates[0]
    archive=Path(hf_hub_download(repo_id=repo,repo_type='dataset',revision=info.sha,
                               filename=entry.rfilename,local_dir=str(dest/'download')))
    sha=file_hash(archive)
    lfs=getattr(entry,'lfs',None)
    expected=getattr(lfs,'sha256',None) if lfs else None
    if expected and expected!=sha:raise ValueError('Official archive checksum mismatch')
    safe_extract(archive,dest/'extracted')
    files=sorted((dest/'extracted').rglob('episode*.hdf5'))
    if len(files)<2:raise RuntimeError('Legacy HDF5 trajectories missing; do not use XPolicyLab data with this adapter')
    parents={f.parent for f in files}
    if len(parents)!=1:raise RuntimeError('Ambiguous task/embodiment roots in archive')
    (dest/'data').mkdir();(dest/'instructions').mkdir()
    for path in files:
        with h5py.File(path) as f:
            q=f['joint_action/vector']
            if q.ndim!=2 or q.shape[1]!=14:raise ValueError('Not legacy 14D joint_action/vector')
            for camera in ('head_camera','left_camera','right_camera'):
                if len(f[f'observation/{camera}/rgb'])!=len(q):raise ValueError('Image/state count mismatch')
        number=int(path.stem.removeprefix('episode').lstrip('_'))
        matching=[]
        for name in (f'episode{number}.json',f'episode_{number}.json'):
            for candidate in (dest/'extracted').rglob(name):
                try:
                    if json.loads(candidate.read_text()).get('seen'):matching.append(candidate)
                except (ValueError,UnicodeError):pass
        if len(matching)!=1:raise RuntimeError(f'Missing or ambiguous seen instructions for {path.name}: {matching}')
        shutil.copyfile(path,dest/'data'/f'episode{number}.hdf5')
        shutil.copyfile(matching[0],dest/'instructions'/f'episode{number}.json')
    receipt=dict(repo=repo,revision=info.sha,filename=entry.rfilename,sha256=sha,episodes=len(files),
                 image_decoder='legacy_bgr',schema='legacy native HDF5, verified keys only',
                 caveat='Image colors and fixed-simulator action replay still require server validation')
    write_json(dest/'download_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--revision',default='ee1626d');a=p.parse_args();download(a.output,a.revision)
