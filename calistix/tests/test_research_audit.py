import sys, unittest, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import research_audit as a

class AuditTests(unittest.TestCase):
 def setUp(self):
  self.gold=[{'source':'s','sent_id':1,'text':'APT28','entities':[[0,5,'threat-actor']]}]
 def test_missing_row_fails(self):
  with self.assertRaisesRegex(ValueError,'keys'):a.checked_predictions(self.gold,[])
 def test_gold_mismatch_fails(self):
  with self.assertRaisesRegex(ValueError,'gold'):a.checked_predictions(self.gold,[{'doc_id':'s:1','entities':[],'predictions':[]}])
 def test_wrong_text_fails(self):
  with self.assertRaisesRegex(ValueError,'text'):a.checked_predictions(self.gold,[{'sentence_key':'s:1','text':'APT29','predictions':[]}])
 def test_bad_offset_fails(self):
  with self.assertRaisesRegex(ValueError,'span'):a.checked_predictions(self.gold,[{'doc_id':'s:1','entities':self.gold[0]['entities'],'predictions':[[0,6,'threat-actor']]}])
 def test_duplicate_id_fails(self):
  r={'doc_id':'s:1','entities':self.gold[0]['entities'],'predictions':[]}
  with self.assertRaisesRegex(ValueError,'duplicate'):a.checked_predictions(self.gold,[r,r])
 def test_valid_empty_preserved(self):
  self.assertEqual(a.checked_predictions(self.gold,[{'doc_id':'s:1','entities':self.gold[0]['entities'],'predictions':[]}]),{'s:1':[]})
 def test_prediction_types_and_substring(self):
  r={'sentence_key':'s:1','text':'APT28','predictions':[{'start':0,'end':5,'label':'threat-actor','text':'APT29'}]}
  with self.assertRaisesRegex(ValueError,'substring'):a.checked_predictions(self.gold,[r])
class CheckpointTests(unittest.TestCase):
 def test_identity_uses_all_model_bytes(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'weights').write_bytes(b'one');(p/'config').write_text('x')
   first=a.checkpoint_identity(p)
   (p/'weights').write_bytes(b'two')
   self.assertNotEqual(first,a.checkpoint_identity(p))
 def test_missing_checkpoint_fails(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):a.checkpoint_identity(Path(d))
class RunProvenanceTests(unittest.TestCase):
 def test_swapped_seed_fails(self):
  r={'run':{'seed':42,'checkpoint_tok2vec_sha256':'c','source_file_sha256':'d','window_unit':'full_sentence'}}
  with self.assertRaisesRegex(ValueError,'provenance'):a.validate_spacy_run([r],1,'c','d')
 def test_wrong_window_fails(self):
  r={'run':{'seed':1,'checkpoint_tok2vec_sha256':'c','source_file_sha256':'d','window_unit':'characters'}}
  with self.assertRaisesRegex(ValueError,'provenance'):a.validate_spacy_run([r],1,'c','d')
if __name__=='__main__':unittest.main()
