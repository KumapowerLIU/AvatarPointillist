"""CPU-only coverage for height rollback defaults at the AR command line."""
import argparse
import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_ar_prefix import add_height_rollback_options, resolve_height_rollback


STANDARD = dict(prompt_tokens=1000,
                sha256='cb50bc92359f8597075616fac5e773d1b6fe5cafa446adbd8ddff726213b7770')


class HeightDefaultsTest(unittest.TestCase):
    def resolve(self, *flags, prefix=STANDARD, **settings):
        parser = argparse.ArgumentParser()
        add_height_rollback_options(parser)
        parser.set_defaults(temp=0., window_size=9600, n_discrete_size=1024)
        args = parser.parse_args(flags)
        vars(args).update(settings)
        return resolve_height_rollback(args, prefix)

    def test_standard_enabled_by_default(self):
        self.assertIs(self.resolve(), True)
        self.assertIs(self.resolve('--height_rollback'), True)

    def test_disable(self):
        for flag in ('--no_height_rollback', '--no-height-rollback'):
            self.assertIs(self.resolve(flag), False)

    def test_custom_prefix_must_opt_in(self):
        other = dict(STANDARD, sha256='0' * 64, path='sequence_mean_floor.npy')
        self.assertIs(self.resolve(prefix=other), False)
        self.assertIs(self.resolve('--height_rollback', prefix=other), True)

    def test_incompatible_default_and_explicit_request(self):
        for change in (dict(prefix=None), dict(prefix=dict(STANDARD, prompt_tokens=4000)),
                       dict(temp=.7), dict(window_size=10000), dict(n_discrete_size=512)):
            with self.subTest(**change):
                self.assertIs(self.resolve(**change), False)
                with self.assertRaises(ValueError):
                    self.resolve('--height_rollback', **change)

    def test_conflicting_flags(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.resolve('--height_rollback', '--no_height_rollback')


if __name__ == '__main__':
    unittest.main()
