import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from annotator.utils import object_list


class DatasetObjectListTest(unittest.TestCase):
    def tearDown(self):
        object_list._CACHE.clear()

    def test_dataset_specific_default_prevents_cross_dataset_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bridge_path = root / "bridge.json"
            fractal_path = root / "fractal.json"
            bridge_path.write_text(json.dumps({
                "episode_000000": {
                    "objects": ["bridge cup"],
                    "interaction_object": "bridge cup",
                },
            }))
            fractal_path.write_text(json.dumps({
                "episode_000000": {
                    "objects": ["fractal apple"],
                    "interaction_object": "fractal apple",
                },
            }))
            paths = {
                "bridge": str(bridge_path),
                "fractal": str(fractal_path),
            }
            with mock.patch.dict(
                object_list.DATASET_OBJECT_LIST_PATHS, paths, clear=True,
            ), mock.patch.dict(
                os.environ, {"SPAVLA_OBJECT_LIST_PATH": ""}, clear=False,
            ):
                bridge = object_list.load_episode_objects(
                    0, dataset_name="bridge",
                )
                fractal = object_list.load_episode_objects(
                    0, dataset_name="fractal",
                )

        self.assertEqual(bridge.interaction_object, "bridge cup")
        self.assertEqual(fractal.interaction_object, "fractal apple")

    def test_environment_override_remains_explicit(self):
        with mock.patch.dict(
            os.environ,
            {"SPAVLA_OBJECT_LIST_PATH": "/tmp/explicit-object-list.json"},
            clear=False,
        ):
            self.assertEqual(
                object_list.resolve_object_list_path(dataset_name="fractal"),
                "/tmp/explicit-object-list.json",
            )

    def test_object_list_path_precedence(self):
        with mock.patch.dict(os.environ, {"SIAVLA_OBJECT_LIST_PATH": "first.json"}, clear=True):
            self.assertEqual(object_list.resolve_object_list_path(dataset_name="bridge"), "first.json")
            os.environ["SPAVLA_OBJECT_LIST_PATH"] = "second.json"
            self.assertEqual(object_list.resolve_object_list_path(dataset_name="bridge"), "second.json")

    def test_robot_is_not_a_graph_object(self):
        info = object_list.EpisodeObjects(
            episode=0,
            objects=["white robot arm", "red apple", "gray countertop"],
        )
        self.assertEqual(
            info.graph_objects,
            ["red apple", "gray countertop"],
        )

    def test_concurrent_workers_parse_large_list_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.json"
            path.write_text(json.dumps({
                "episode_000000": {"objects": ["apple"]},
            }))
            barrier = threading.Barrier(8)

            def load_once(_):
                barrier.wait()
                return object_list._load_json(str(path))

            with mock.patch.object(
                object_list.json,
                "load",
                wraps=object_list.json.load,
            ) as json_load, ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(load_once, range(8)))

        self.assertTrue(all(result is results[0] for result in results))
        self.assertEqual(json_load.call_count, 1)


if __name__ == "__main__":
    unittest.main()
