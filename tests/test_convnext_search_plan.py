import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/milestone2/classification"))
from convnext_search_plan import *
from run_convnext_random_search import aggregate, audit_summary

class SearchTests(unittest.TestCase):
    def test_plan(self):
        a=generate_plan(); self.assertEqual(a,generate_plan())
        self.assertEqual(len(a["trials"]),30)
        self.assertEqual(len(a["space"]),6)
        for k in ("batch_size","dropout","label_smoothing","augmentation_strength"):
            self.assertEqual(set(t[k] for t in a["trials"]),set(SPACE[k]))
        for t in a["trials"]:
            self.assertTrue(2e-5<=t["initial_lr"]<=1e-4 and 1e-5<=t["weight_decay"]<=1e-2)
    def test_selection(self):
        self.assertEqual(choose_candidate([])["source"],"initial_reference")
        self.assertEqual(choose_candidate([{"val_accuracy":710/736,"val_macro_f1":.99}])["source"],"initial_reference")
        self.assertEqual(choose_candidate([{"val_accuracy":712/736,"val_macro_f1":.95}])["source"],"random_search")
        self.assertEqual(choose_candidate([{"val_accuracy":711/736,"val_macro_f1":.97}])["source"],"random_search")
    def test_manifest_refuses_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.assertEqual(init_plan(root),init_plan(root))
            (root/"search_plan.json").write_text("{}")
            with self.assertRaises(ValueError):init_plan(root)
    def test_audit_detects_mismatch(self):
        # Synthetic fixture only; never exported as experimental data.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=init_plan(root);cfg=plan["trials"][0]
            trial=root/"trial_01";trial.mkdir()
            y=np.arange(736)%37;p=y.copy();cm=np.zeros((37,37),np.int64);np.add.at(cm,(y,p),1)
            for n,x in [("labels",y),("predictions",p),("confusion_matrix",cm)]:np.save(trial/f"val_{n}.npy",x)
            (trial/"best_weights.pt").write_bytes(b"synthetic fixture")
            s=dict(cfg,status="completed",val_accuracy=1.,val_macro_f1=1.,correct_predictions=736,best_epoch=1,
                   epochs_completed=6,training_seconds=1.,inference_ms_per_image=1.,inference_batch_size=16,
                   parameters=1,model_size_mib=1.,checkpoint_sha256=sha256(trial/"best_weights.pt"),
                   environment={"gpu":"fixture","split_sha256":plan["split_sha256"]},test_evaluated=False)
            atomic_json(trial/"summary.json",s)
            self.assertEqual(audit_summary(trial,cfg,plan,y)["val_accuracy"],1.)
            rows,status=aggregate(root,plan,y,make_plots=False)
            self.assertEqual(status["completed"],1);self.assertEqual(status["remaining"],29)
            self.assertFalse(status["final_selection_frozen"]);self.assertEqual(len(rows),30)
            p[0]=1;np.save(trial/"val_predictions.npy",p)
            with self.assertRaises(ValueError):audit_summary(trial,cfg,plan,y)

if __name__=="__main__":unittest.main()
