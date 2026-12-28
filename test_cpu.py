import unittest
import numpy as np
from prepare import split_train
from select_data import sifd_scores,hierarchy
from common import encode

class TestPipeline(unittest.TestCase):
    def test_sifd_global(self):
        d=np.array([.1,.2,.3,.4])
        s,t=sifd_scores(d,np.array([0,2,4]),.5)
        self.assertTrue(np.isnan(s[0]))
        self.assertAlmostEqual(t,.3)
        self.assertAlmostEqual(s[1],np.exp(-.35))
    def test_selection(self):
        s=np.array([[.92,.85,.97,1.2],[.92,.88,.65,1.2]])
        idx,m,v=hierarchy(s,1,2.)
        self.assertEqual(idx.tolist(),[0])
        self.assertAlmostEqual(v[0],0)
    def test_split(self):
        rows=[dict(question=f"q{i}",group=str(i//2)) for i in range(10)]
        t,v=split_train(rows,2,42,[dict(question="q0")])
        self.assertFalse({r["group"] for r in t}&{r["group"] for r in v})
        self.assertNotIn("q0",[r["question"] for r in t+v])
    def test_answer_mask(self):
        class T:
            eos_token_id=9
            def apply_chat_template(self,*a,**k): return "P"
            def encode(self,s,**k): return [ord(x) for x in s]
        e=encode(T(),dict(question="Q",answer="A"),8)
        self.assertEqual(e["labels"],[-100,65,9])
        self.assertEqual(encode(T(),dict(question="Q",answer="A"),2),None)

if __name__=="__main__": unittest.main()
