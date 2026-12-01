import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analysisManager import (
	basicSampler,
	optimiseRoutine,
	runManager,
	searchRoutine,
	stage,
)
runManagerModule = importlib.import_module('analysisManager.runManager')


def scoreStage(x, y, **kwargs):
	return {'score': -((x - 0.5) ** 2 + (y - 0.5) ** 2)}


def maximiseScore(row):
	return -row.get('score', 0.0)


class ArchiveTests(unittest.TestCase):
	def test_search_routine_round_trips_definition_and_ids(self):
		stages = [stage(scoreStage, inputs=['x', 'y'], name='score')]
		routine = searchRoutine(
			basicSampler(x=(0.0, 1.0), y=(0.0, 1.0)),
			density=2,
			method='grid',
			name='search',
		)
		with tempfile.TemporaryDirectory() as data_dir, patch.object(
			runManagerModule, 'dataDir', Path(data_dir)
		):
			manager = runManager(
				stages=stages,
				routines=[routine],
				name='search-run',
				configuration={'mode': 'test'},
				verbose=False,
			)
			manager.runRoutines()
			archive_path = manager.basePath

			self.assertTrue((archive_path / 'run.json').is_file())
			self.assertTrue(
				(archive_path / 'routines' / '000-search' / 'definition.json').is_file()
			)
			self.assertTrue(
				(archive_path / 'routines' / '000-search' / 'results.csv').is_file()
			)

			loaded = runManager.fromArchive(archive_path)
			self.assertTrue(loaded.isArchive)
			self.assertEqual(loaded.name, 'search-run')
			self.assertEqual(len(loaded.routines), 1)
			record = loaded.getRoutine(0)
			self.assertEqual(record.type, 'search')
			self.assertEqual(record.search['method'], 'grid')
			self.assertEqual(record.search['density'], 2)
			self.assertEqual(
				sorted(record.ids),
				sorted(manager.routines[0].df['ID'].tolist()),
			)
			self.assertIn('Routine', loaded.df.columns)
			self.assertEqual(len(loaded.df), len(manager.df))
			with self.assertRaises(RuntimeError):
				loaded.runRoutines()

	def test_optimise_routine_round_trips_history_and_pareto_ids(self):
		stages = [stage(scoreStage, inputs=['x', 'y'], name='score')]
		routine = optimiseRoutine(
			basicSampler(x=(0.0, 1.0), y=(0.0, 1.0)),
			targetFunction=maximiseScore,
			name='optimise',
			pop_size=4,
			n_offsprings=2,
			n_gen=2,
			seed=1,
		)
		with tempfile.TemporaryDirectory() as data_dir, patch.object(
			runManagerModule, 'dataDir', Path(data_dir)
		):
			manager = runManager(
				stages=stages,
				routines=[routine],
				name='optimise-run',
				verbose=False,
			)
			manager.runRoutines()
			self.assertIn('F_0', routine.df.columns)
			self.assertIn('CV', routine.df.columns)
			self.assertIn('pareto_rank', routine.df.columns)

			loaded = runManager.fromArchive(manager.basePath)
			record = loaded.getRoutine(0)
			self.assertEqual(record.type, 'optimise')
			self.assertEqual(record.definition['objectives']['count'], 1)
			self.assertIn('F_0', record.df.columns)
			self.assertIn('pareto_rank', record.df.columns)

			final_ids = record.definition['result']['final_population_ids']
			self.assertTrue(final_ids)
			self.assertTrue(set(record.paretoIds()).issubset(set(record.ids)))
			self.assertTrue(set(record.archiveParetoIds()).issubset(set(record.ids)))

			history = record.history()
			self.assertTrue(history)
			for generation in history:
				for label in ('population', 'offspring'):
					if label not in generation:
						continue
					self.assertTrue(
						set(generation[label]['ids']).issubset(set(record.ids))
					)

	def test_constrained_optimise_archive_records_feasibility(self):
		stages = [stage(scoreStage, inputs=['x', 'y'], name='score')]
		routine = optimiseRoutine(
			basicSampler(x=(0.0, 1.0), y=(0.0, 1.0)),
			targetFunction=maximiseScore,
			name='constrained',
			pop_size=4,
			n_offsprings=2,
			n_gen=2,
			seed=1,
			constraints=[lambda row: row.get('score', 0.0) + 0.1],
		)
		with tempfile.TemporaryDirectory() as data_dir, patch.object(
			runManagerModule, 'dataDir', Path(data_dir)
		):
			manager = runManager(
				stages=stages,
				routines=[routine],
				name='constrained-run',
				verbose=False,
			)
			manager.runRoutines()
			self.assertIn('G_0', routine.df.columns)
			self.assertIn('CV', routine.df.columns)

			loaded = runManager.fromArchive(manager.basePath)
			record = loaded.getRoutine(0)
			self.assertEqual(record.definition['constraints']['count'], 1)
			self.assertIn('G_0', record.df.columns)
			self.assertTrue(
				set(record.paretoIds()).issubset(set(record.pareto['feasible_ids']))
			)

	def test_legacy_archive_loads_per_design_points_with_warning(self):
		with tempfile.TemporaryDirectory() as data_dir:
			base = Path(data_dir) / 'legacy'
			design_point = base / 'abc123'
			design_point.mkdir(parents=True)
			with (design_point / 'inputs.json').open('w') as handle:
				json.dump({'x': 0.5, 'ID': 'abc123'}, handle)
			with (design_point / 'results.json').open('w') as handle:
				json.dump({'score': 1.5, 'pass': 'score'}, handle)

			loaded = runManager.fromArchive(base)
			self.assertEqual(len(loaded.routines), 1)
			record = loaded.routines[0]
			self.assertEqual(record.type, 'unknown')
			self.assertEqual(record.ids, ['abc123'])
			self.assertEqual(loaded.df.loc[0, 'score'], 1.5)
			self.assertTrue(loaded.archiveWarnings)


if __name__ == '__main__':
	unittest.main()
