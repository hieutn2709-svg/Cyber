"""Index and accounting tests. No model, Google Drive or training required."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from window_dev import plan, stitch, delta_audit


class WindowTests(unittest.TestCase):
    def test_edges_and_reconstruction(self):
        for n in [0, 1, 253, 254, 255, 380, 381, 8500]:
            windows, owner = plan(n)
            self.assertTrue(all(end-start<=254 for start,end in windows))
            self.assertEqual(windows[0], (0,min(n,254)))
            self.assertEqual(windows[-1][1], n)
            self.assertEqual(stitch(windows,owner,[range(a,b) for a,b in windows]),list(range(n)))
            self.assertEqual(len(windows)==1, n<=254)
            for prev, cur in zip(windows,windows[1:]):
                self.assertEqual(prev[1]-cur[0],128)

    def test_ties_keep_first_window(self):
        b, own = plan(7,5,3)
        self.assertEqual(stitch(b,own,[[1]*5,[2]*5]),[1,1,1,1,2,2,2])

    def test_continuation_at_seam_and_duplicate_offsets(self):
        b, own = plan(6,4,2)
        # Two byte tokens may have the same raw offset. Neither is dropped.
        self.assertEqual(stitch(b,own,[["O","B","I","O"],["O","I","I","O"]]),
                         ["O","B","I","I","I","O"])
        with self.assertRaises(ValueError):
            stitch(b,own,[[0]*3,[1]*4])

    def test_invalid_hop(self):
        for overlap in [-1,4,5]:
            with self.assertRaises(ValueError):
                plan(255,4,overlap)

    def test_already_correct_and_wrong_label(self):
        a,b,c,d,e,f = range(6)
        m=delta_audit([a,b,c,d],[a,b,e],[a,c,d,f],{a,c})
        self.assertEqual([m[k] for k in ("recovered","other_gains","lost","new_fp","removed_fp")],
                         [1,1,1,1,1])


if __name__ == "__main__":
    unittest.main()
