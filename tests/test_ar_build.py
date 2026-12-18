"""Check argument handling on Bash 3/4 and newer shells without using a GPU."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/build_ar_query.sh'


class QueryBuilderTest(unittest.TestCase):
    def run_build(self, folder, version, compiler=None):
        nvcc = folder / 'fake nvcc'
        nvcc.write_text('''#!/usr/bin/env bash
set -eu
if [[ "$1" == "--version" ]]; then echo "Cuda compilation tools, release $RELEASE, V12"; exit 0; fi
printf '%s\\n' "$@" > "$CALL"
while [[ "$1" != "-o" ]]; do shift; done
printf 'test' > "$2"
''')
        nvcc.chmod(0o755)
        env = dict(os.environ, NVCC=str(nvcc), CALL=str(folder / 'args'), RELEASE=version)
        env.pop('CXX', None)
        if compiler is not None:
            env['CXX'] = compiler
        return subprocess.run(['bash', str(SCRIPT), str(folder / 'build path')],
                              env=env, capture_output=True, text=True)

    def test_build_with_and_without_host_compiler(self):
        for compiler in (None, '', '/tmp/tool chain/g++'):
            with self.subTest(compiler=compiler), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                process = self.run_build(root, '12.4', compiler)
                self.assertEqual(process.returncode, 0, process.stderr)
                args = (root / 'args').read_text().splitlines()
                self.assertEqual(args[:args.index('-O3')], ['-ccbin',compiler] if compiler else [])
                self.assertIn('--fmad=false', args)
                self.assertIn('-arch=sm_90', args)
                self.assertNotIn('--use_fast_math', args)
                output = root/'build path'/('libap_query-'+hashlib.sha256(b'test').hexdigest()+'.so')
                self.assertEqual(Path(process.stdout.strip()), output)
                self.assertEqual(list(output.parent.iterdir()), [output])
                self.assertEqual(output.read_bytes(), b'test')

    def test_rejects_other_toolkit_before_compiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            process = self.run_build(root, '12.5')
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('12.4', process.stderr)
            self.assertFalse((root/'args').exists())


if __name__ == '__main__':
    unittest.main()
