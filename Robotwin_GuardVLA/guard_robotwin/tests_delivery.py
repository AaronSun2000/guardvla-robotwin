"""Delivery contracts that do not require CUDA or a full VLA checkpoint."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from torch import nn
from .input_pipeline import Batches
from .placement import ModelRoute, SharedProjector, Result
from .download import safe_extract


class DeliveryContracts(unittest.TestCase):
    def test_rgb_cache_preserves_source_and_values(self):
        import h5py
        import numpy as np
        from .cache import cache
        from .common import file_hash
        from .data import rgb_frame
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/'raw';raw.mkdir();instructions=root/'instructions';instructions.mkdir()
            (instructions/'episode0.json').write_text('{"seen":["place cup"]}')
            frames=np.arange(2*12*16*3,dtype=np.uint8).reshape(2,12,16,3)
            c=dict(image_decoder='standard_rgb',image_size=8,cameras=['head_camera','left_camera','right_camera'])
            source=raw/'episode0.hdf5'
            with h5py.File(source,'x') as f:
                f['joint_action/vector']=np.zeros((2,14),dtype=np.float32)
                for camera in c['cameras']:f[f'observation/{camera}/rgb']=frames
            original_hash=file_hash(source)
            cache(c,raw,instructions,root/'cache')
            self.assertEqual(original_hash,file_hash(source))
            with h5py.File(root/'cache/data/episode0.hdf5') as f:
                for camera in c['cameras']:
                    np.testing.assert_array_equal(f[f'observation/{camera}/rgb'][0],rgb_frame(frames[0],None,8))

    def test_distributed_draws_and_resume(self):
        c=dict(train_seed=42,max_steps=4,grad_accumulation_steps=4,batch_size=1)
        rows=[list(Batches(101,c,r,8,0)) for r in range(8)]
        seeds=[item[1] for rank in rows for batch in rank for item in batch]
        self.assertEqual(len(seeds),len(set(seeds)))
        for rank in range(8):
            self.assertEqual(rows[rank][8:],list(Batches(101,c,rank,8,2)))
        self.assertEqual(len(rows[0][:4])*8,32)

    def test_original_alignment_route_preserves_gradients(self):
        common=nn.Linear(2,2,bias=False)
        with torch.no_grad():common.weight.copy_(torch.eye(2))
        class FrozenModel(nn.Module):
            def __init__(self):
                super().__init__();self.projector=SharedProjector(common,'cpu')
            def forward(self, pixel_values, proprio, proprio_projector, **kwargs):
                p=self.projector(pixel_values)
                return Result(hidden_states=(p+proprio_projector(proprio),),projector_features=p)
        routes=[]
        for scale in (1.,2.,3.):
            prop=nn.Linear(2,2,bias=False)
            with torch.no_grad():prop.weight.copy_(torch.eye(2)*scale)
            prop.requires_grad_(False)
            routes.append(ModelRoute(FrozenModel(),prop,'cpu','cpu'))
        outputs=[m(pixel_values=torch.ones(1,2),proprio=torch.ones(1,2),proprio_projector=None) for m in routes]
        for i,out in enumerate(outputs):torch.testing.assert_close(out.hidden_states[-1],torch.full((1,2),float(i+2)))
        sum(out.hidden_states[-1].sum()+out['projector_features'].sum() for out in outputs).backward()
        torch.testing.assert_close(common.weight.grad,torch.full((2,2),6.))

    def test_zip_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with zipfile.ZipFile(root/'bad.zip','w') as z:z.writestr('../escape','bad')
            with self.assertRaises(ValueError):safe_extract(root/'bad.zip',root/'out')
            self.assertFalse((root/'escape').exists())


if __name__=='__main__':unittest.main(verbosity=2)
