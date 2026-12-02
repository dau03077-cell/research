"""Small CPU tensor updates only; no image generation, files or real training data."""
import contextlib
import copy
import importlib.util
import io
import unittest

AVAILABLE = all(importlib.util.find_spec(n) is not None for n in ("torch", "numpy", "torchvision"))


@unittest.skipUnless(AVAILABLE, "torch/numpy/torchvision unavailable; real epoch runtime test skipped")
class EpochRuntime(unittest.TestCase):
    def check_weight(self, weight):
        import torch
        import train_codeword as original
        from paired_epoch import train_mixed_fixed_budget_epoch_uniform as repaired
        from paired_ablation_core import StepObserver
        torch.set_num_threads(1)
        torch.manual_seed(314159)
        seed_model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8), torch.nn.ReLU(), torch.nn.Linear(8, 10))
        clean = [(torch.randn(2, 4), torch.tensor([i%10,(i+1)%10])) for i in range(10)]
        active = ["id_0", "id_1", "id_2"]
        words = {identity:[(p+k)%10 for p in range(16)] for k,identity in enumerate(active)}
        wm = {identity:[(torch.randn(4),torch.tensor(words[identity][p]),p,identity) for p in range(16)] for identity in active}
        positions = {i:[[p] for p in range(16)] for i in active}
        class Observer(StepObserver):
            # Production capture/after_update used; only full-run budget/order assertions
            # replaced for this 10-step/30-watermark fixture.
            def before_update(self):
                assert self.pending is not None and len(self.pending["watermark_refs"]) == 3
                self.before += 1
            def after_update(self):
                row=self.pending
                # Production bookkeeping expects 200 samples/position. Fixture index p maps p.
                refs=row["watermark_refs"]
                row["watermark_refs"]=[[i,p*200,p] for i,idx,p in refs]
                super().after_update()
        records=[]
        for fn, observed in ((original.train_mixed_fixed_budget_epoch_uniform,False),(repaired,True)):
            model=copy.deepcopy(seed_model)
            opt=torch.optim.SGD(model.parameters(),lr=.0001,momentum=.9,weight_decay=.0005)
            capture=io.StringIO()
            observer=Observer(capture)
            observer.before=0
            observer.start_epoch(0,type("Loader",(),{"current_indices":[0,1]})(),[])
            kwargs={"observer":observer} if observed else {}
            with contextlib.redirect_stdout(io.StringIO()):
                stats=fn(model,clean,wm,positions,active,words,opt,torch.nn.CrossEntropyLoss(),"cpu",30,614159,
                         margin_weight=weight,margin=1.,**kwargs)
            self.assertEqual(stats["mixed_steps"],10)
            self.assertEqual(stats["n_wm_samples"],30)
            self.assertTrue(opt.state)
            self.assertFalse(torch.equal(model[0].weight,seed_model[0].weight))
            if observed:
                self.assertEqual((observer.before,observer.steps,observer.wm_total),(10,10,30))
                self.assertEqual(len(capture.getvalue().splitlines()),10)
            records.append((stats,model.state_dict(),opt.state_dict()))
        self.assertEqual(records[0][0],records[1][0])
        for key in records[0][1]:
            torch.testing.assert_close(records[0][1][key],records[1][1][key],rtol=0,atol=0)
        self.assertEqual(records[0][2]["param_groups"],records[1][2]["param_groups"])
        for index,state in records[0][2]["state"].items():
            for key,value in state.items():
                torch.testing.assert_close(value,records[1][2]["state"][index][key],rtol=0,atol=0)

    def test_margin_disabled_matches_original_updates(self): self.check_weight(0.)
    def test_margin_enabled_matches_original_updates(self): self.check_weight(.5)


if __name__ == "__main__": unittest.main()
