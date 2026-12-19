import unittest,tempfile
from common import *
from evaluator.tier2_eval_independent import score
class TestPilot(unittest.TestCase):
    def test_frozen(self):
        verify_frozen();self.assertEqual(len(read_rows('train')),14103);self.assertEqual(len(read_rows('dev')),1385)
    def test_labels(self):self.assertEqual(len(LABELS),21);self.assertEqual(len(BIO),43);self.assertEqual(len(L2),43)
    def sample(self,n):
        return {'input_ids':[0]+list(range(10,10+n))+[2],'attention_mask':[1]*(n+2),'special_tokens_mask':[1]+[0]*n+[1],'offset_mapping':[(0,0)]+[(i,i+1) for i in range(n)]+[(0,0)]}
    def test_alignment_and_truncation(self):
        text='ABCDEF';gold=[(0,2,'tool'),(4,6,'file')];tags,c,detail=alignment(text,gold,self.sample(6),self.sample(4));self.assertEqual(c['REPRESENTABLE'],1);self.assertEqual(c['TRUNCATED_BY_MAX_LENGTH'],1);self.assertEqual(tags[1:3],[L2['B-tool'],L2['I-tool']]);self.assertEqual(tags[0],-100)
    def test_partial_mask(self):
        tags,c,_=alignment('ABCDEF',[(2,5,'file')],self.sample(6),self.sample(4));self.assertEqual(c['TRUNCATED_BY_MAX_LENGTH'],1);self.assertEqual(tags[3:5],[-100,-100])
    def test_decoder(self):
        text='éAB';out=decode(text,self.sample(3),[-100,L2['B-tool'],L2['I-tool'],0,-100],'x','m');self.assertEqual(out[0]['text'],'éA');self.assertIsNone(out[0]['confidence']);self.assertEqual(out[0]['end'],2)
    def test_malformed(self):
        row={'doc_id':'x','start':0,'end':2,'label':'tool','text':'WRONG','model_id':'m','confidence':None,'confidence_status':'UNCALIBRATED'}
        with self.assertRaises(ValueError):validate_predictions('AB','x',[row],'m')
    def test_metric_full_gold(self):
        r=score([('x',[(0,1,'tool'),(2,3,'file')],[(0,1,'tool')])]);self.assertEqual(r['tp']+r['fn'],2);self.assertEqual(r['fn'],1)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'a').write_text('x');write_manifest(p);verify_manifest(p);(p/'a').write_text('y')
            with self.assertRaises(RuntimeError):verify_manifest(p)
    def test_ce(self):
        import torch
        z=torch.randn(1,3,43,requires_grad=True);y=torch.tensor([[0,1,-100]]);loss=torch.nn.functional.cross_entropy(z.reshape(-1,43),y.reshape(-1),ignore_index=-100);loss.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertTrue((z.grad[0,2]==0).all())
if __name__=='__main__':unittest.main(verbosity=2)
