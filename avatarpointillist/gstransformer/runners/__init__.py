# Copyright (c)  2024-2025, The Alibaba 3DAIGC Team Authors. 
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load only the requested runner, keeping training and inference independent."""
from importlib import import_module

from gstransformer.utils.registry import Registry


class _RunnerRegistry(Registry):
    _modules = {"infer.lam": ".infer", "train.lam": ".train"}

    def __contains__(self, name):
        return name in self._modules or super().__contains__(name)

    def __getitem__(self, name):
        if name in self._modules and not super().__contains__(name):
            import_module(self._modules[name], __name__)
        return super().__getitem__(name)


REGISTRY_RUNNERS = _RunnerRegistry()


def __getattr__(name):
    if name in ("LAMInferrer", "LAMTrainer"):
        return REGISTRY_RUNNERS["infer.lam" if name == "LAMInferrer" else "train.lam"]
    raise AttributeError(name)
