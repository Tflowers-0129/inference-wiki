from pathlib import Path
import runpy
import unittest


labs = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts' / 'chapter_labs.py'))


class ChapterLabs(unittest.TestCase):
    def test_download_keeps_local_link_and_online_player_at_same_step(self):
        source = '[回到算例](#layer-mix)\n\n<!-- LAYER_MIX -->\n\n接着算路由。'
        result = labs['portable_labs'](source, 'model-layers.html')
        self.assertIn('[回到算例](#layer-mix)', result)
        self.assertIn('<a id="layer-mix"></a>', result)
        self.assertIn(f"({labs['SITE']}model-layers.html#layer-mix)\n\n接着算路由。", result)
        self.assertNotIn('<!-- LAYER_MIX -->', result)

    def test_shared_speculation_template_inserts_each_step_only_once(self):
        verification = labs['fragment']('SPEC_PLAYER')
        streaming = labs['fragment']('SPEC_STREAM')
        self.assertIn('id="spec-player"', verification)
        self.assertNotIn('id="spec-stream"', verification)
        self.assertIn('id="spec-stream"', streaming)
        self.assertNotIn('id="spec-player"', streaming)

    def test_unregistered_player_cannot_disappear_silently(self):
        with self.assertRaises(KeyError):
            labs['portable_labs']('<!-- NEW_LAB -->', 'article.html')
