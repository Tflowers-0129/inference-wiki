from pathlib import Path
import runpy
import sys
import unittest


class SamplingNotation(unittest.TestCase):
    def test_half_open_interval_does_not_become_part_of_a_source_link(self):
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        sys.path.insert(0, str(scripts))
        try:
            inline = runpy.run_path(str(scripts / 'build-chapters.py'))['inline']
        finally:
            sys.path.pop(0)
        rendered = inline('从 [0,1) 抽取随机数，见 [采样源码](https://example.org/sample)。')
        self.assertTrue(rendered.startswith('从 [0,1) 抽取随机数，见 <a '))
        self.assertIn('>采样源码</a>', rendered)
