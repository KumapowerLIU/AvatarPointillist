# 
# Toyota Motor Europe NV/SA and its affiliated companies retain all intellectual 
# property and proprietary rights in and to this software and related documentation. 
# Any commercial use, reproduction, disclosure or distribution of this software and 
# related documentation without an express license agreement from Toyota Motor Europe NV/SA 
# is strictly prohibited.
#


from typing import Literal, List
from copy import deepcopy
import json
import argparse
import sys
import tempfile
from pathlib import Path
import shutil
import random


class NeRFDatasetAssembler:
    def __init__(self, src_folders: List[Path], tgt_folder: Path, division_mode: Literal['random_single', 'random_group', 'last']='random_group'):
        if len(set(src_folders)) != len(src_folders) or len(src_folders) < 2:
            raise ValueError("Provide at least two distinct sequences for the train/test split")
        if any(sf.parent != tgt_folder.parent for sf in src_folders):
            raise ValueError("All sources and the output must be siblings under one subject")
        self.tgt_folder = tgt_folder
        self.num_timestep = 0
        self.cameras = None
        subject = src_folders[0].parent.name
        rng = random.Random(int(subject) if subject.isdigit() else subject)
        count = len(src_folders)
        if division_mode == "last":
            held_out = {count - 1}
        elif division_mode == "random_single":
            held_out = {int(rng.random() * count)}
        elif division_mode == "random_group":
            held_out = {min(count - 1, group * 10 + rng.randint(0, 9))
                        for group in range(max(1, count // 10))}
        else:
            raise ValueError(f"Unknown division mode {division_mode}")
        self.src_folders_train = [s for i, s in enumerate(src_folders) if i not in held_out]
        self.src_folders_test = [s for i, s in enumerate(src_folders) if i in held_out]

    def write(self):
        target = self.tgt_folder
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        with tempfile.TemporaryDirectory(prefix=".merge-", dir=target.parent) as staging:
            self.tgt_folder = Path(staging) / target.name
            self.combine_dbs(self.src_folders_train, division="train")
            self.combine_dbs(self.src_folders_test, division="test")
            from data_preparation.checks import describe_union

            provenance = describe_union(self.tgt_folder, self.src_folders_train + self.src_folders_test)
            (self.tgt_folder / "checksums.json").write_text(json.dumps(provenance, indent=2) + "\n")
            self.tgt_folder.rename(target)
        self.tgt_folder = target

    def combine_dbs(self, src_folders, division):
        from data_preparation.checks import sequence

        db = None
        for src_folder in src_folders:
            dbi = sequence(src_folder)
            if self.cameras is None:
                self.cameras = dbi["camera_indices"]
            elif self.cameras != dbi["camera_indices"]:
                raise ValueError(f"Inconsistent camera set or order in {src_folder}")
            dbi['timestep_indices'] = [t + self.num_timestep for t in dbi['timestep_indices']]
            self.num_timestep += len(dbi['timestep_indices'])
            for frame in dbi['frames']:
                # drop keys that are irrelevant for a combined dataset
                frame.pop('timestep_index_original', None)  # Use pop with default to avoid KeyError
                frame.pop('timestep_id', None)

                # accumulate timestep indices
                frame['timestep_index'] = dbi['timestep_indices'][frame['timestep_index']]

                # complement the parent folder - relative path from target to source
                frame['file_path'] = str(Path('..') / Path(src_folder.name) / frame['file_path'])
                frame['flame_param_path'] = str(Path('..') / Path(src_folder.name) / frame['flame_param_path'])
                if frame.get("fg_mask_path"):
                    frame["fg_mask_path"] = str(Path("..") / src_folder.name / frame["fg_mask_path"])
            
            if db is None:
                db = dbi
            else:
                db['frames'] += dbi['frames']
                db['timestep_indices'] += dbi['timestep_indices']
            
        if not self.tgt_folder.exists():
            self.tgt_folder.mkdir(parents=True)
        
        if division == 'train':
            # copy the canonical flame param
            cano_flame_param_path = src_folders[0] / "canonical_flame_param.npz"
            tgt_flame_param_path = self.tgt_folder / f"canonical_flame_param.npz"
            print(f"Copying canonical flame param: {tgt_flame_param_path}")
            shutil.copy(cano_flame_param_path, tgt_flame_param_path)

            # leave one camera for validation
            db_train = {k: v for k, v in db.items() if k not in ['frames', 'camera_indices']}
            db_train['frames'] = []
            db_val = deepcopy(db_train)

            if len(db['camera_indices']) > 1:
                # when having multiple cameras, leave one camera for validation (novel-view sythesis)
                if 8 in db['camera_indices']:
                    # use camera 8 for validation (front-view of the NeRSemble dataset)
                    db_train['camera_indices'] = [i for i in db['camera_indices'] if i != 8]
                    db_val['camera_indices'] = [8]
                else:
                    # use the last camera for validation
                    db_train['camera_indices'] = db['camera_indices'][:-1]
                    db_val['camera_indices'] = [db['camera_indices'][-1]]
            else:
                # when only having one camera, we create an empty validation set
                db_train['camera_indices'] = db['camera_indices']
                db_val['camera_indices'] = []

            for frame in db['frames']:
                if frame['camera_index'] in db_train['camera_indices']:
                    db_train['frames'].append(frame)
                elif frame['camera_index'] in db_val['camera_indices']:
                    db_val['frames'].append(frame)
                else:
                    raise ValueError(f"Unknown camera index: {frame['camera_index']}")
                
            write_json(db_train, self.tgt_folder, 'train')
            write_json(db_val, self.tgt_folder, 'val')

            with open(self.tgt_folder / 'sequences_trainval.txt', 'w') as f:
                for folder in src_folders:
                    f.write(folder.name + '\n')
        else:
            db['timestep_indices'] = sorted(db['timestep_indices'])
            write_json(db, self.tgt_folder, division)

            with open(self.tgt_folder / f'sequences_{division}.txt', 'w') as f:
                for folder in src_folders:
                    f.write(folder.name + '\n')

    
def write_json(db, tgt_folder, division=None):
    fname = "transforms.json" if division is None else f"transforms_{division}.json"
    json_path = tgt_folder / fname
    print(f"Writing database: {json_path}")
    with open(json_path, "w") as f:
        json.dump(db, f, indent=4)
    
def main(src_folders, tgt_folder, division_mode="random_group"):
    NeRFDatasetAssembler(src_folders, tgt_folder, division_mode).write()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description="Combine tracked sequences for one subject")
    parser.add_argument("--src_folders", "--src-folders", nargs="+", type=Path, required=True)
    parser.add_argument("--tgt_folder", "--tgt-folder", type=Path, required=True)
    parser.add_argument("--division_mode", "--division-mode", default="random_group",
                        choices=("random_group", "random_single", "last"))
    main(**vars(parser.parse_args()))
