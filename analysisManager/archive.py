"""Results-only archive support for :class:`analysisManager.runManager`.

The run manager already caches each design point under ``<run>/<ID>/``. This
module adds the missing run-scoped metadata needed to replay a completed run
from the archive alone:

* ``run.json`` describes the run, its stages and the ordered routines.
* ``routines/<index>-<type>/definition.json`` describes the sampler and the
  options used to define a routine (density, pymoo settings, ...).
* ``routines/<index>-<type>/results.csv`` is that routine's result DataFrame.
* ``routines/<index>-<type>/history.jsonl`` holds optimisation generations.

No callables are stored. Optimisation objectives and constraints are persisted
as ``F_*``/``G_*`` columns so Pareto-front IDs can be identified without the
original target function.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from analysisManager.utils import hashRow

SCHEMA_VERSION = 1
RUN_JSON = 'run.json'
ROUTINES_DIR = 'routines'
DEFINITION_JSON = 'definition.json'
RESULTS_CSV = 'results.csv'
HISTORY_JSONL = 'history.jsonl'

# ---------------------------------------------------------------------------
# JSON / serialisation helpers
# ---------------------------------------------------------------------------

def _jsonSafe(value: Any) -> Any:
	"""Recursively convert values into plain JSON-compatible Python types."""
	if value is None or isinstance(value, (str, int, float, bool)):
		return value
	if isinstance(value, np.generic):
		return value.item()
	if isinstance(value, np.ndarray):
		return _jsonSafe(value.tolist())
	if isinstance(value, Path):
		return str(value)
	if isinstance(value, dict):
		return {str(key): _jsonSafe(item) for key, item in value.items()}
	if isinstance(value, (list, tuple, set)):
		return [_jsonSafe(item) for item in value]
	try:
		json.dumps(value)
		return value
	except (TypeError, ValueError):
		return repr(value)


def _classPath(value: Any) -> str:
	cls = value if isinstance(value, type) else type(value)
	module = getattr(cls, '__module__', '')
	qualname = getattr(cls, '__qualname__', getattr(cls, '__name__', repr(cls)))
	return '{}.{}'.format(module, qualname) if module else qualname


def _callableDescription(value: Any) -> dict[str, Any]:
	module = getattr(value, '__module__', None)
	qualname = getattr(value, '__qualname__', None)
	if module and qualname and '<lambda>' not in qualname:
		return {'kind': 'callable', 'module': module, 'qualname': qualname}
	return {'kind': 'callable', 'repr': repr(value)}


def _describeValue(value: Any) -> Any:
	"""Describe a construction option without storing a live Python object."""
	if value is None or isinstance(value, (str, int, float, bool)):
		return value
	if isinstance(value, np.generic):
		return value.item()
	if isinstance(value, np.ndarray):
		return _jsonSafe(value)
	if isinstance(value, dict):
		return {str(key): _describeValue(item) for key, item in value.items()}
	if isinstance(value, (list, tuple, set)):
		return [_describeValue(item) for item in value]
	if isinstance(value, type) or callable(value):
		return _callableDescription(value)
	return {'kind': 'object', 'class': _classPath(value), 'repr': repr(value)}


def _versions() -> dict[str, str]:
	versions = {'python': platform.python_version()}
	for distribution in ('analysis-manager', 'numpy', 'pandas', 'scipy', 'pymoo'):
		try:
			versions[distribution] = importlib.metadata.version(distribution)
		except importlib.metadata.PackageNotFoundError:
			continue
	return versions


def _utcNow() -> str:
	return datetime.now(timezone.utc).isoformat()


def _dedupe(values: list[str]) -> list[str]:
	seen = set()
	result = []
	for value in values:
		if value not in seen:
			seen.add(value)
			result.append(value)
	return result


# ---------------------------------------------------------------------------
# Object -> definition
# ---------------------------------------------------------------------------

def samplerDefinition(sampler: Any) -> dict[str, Any]:
	"""Serialise a sampler's design space into a plain dictionary."""
	from analysisManager.sampling import (
		basicSampler,
		definedSampler,
		exponentialDistribution,
		linearDistribution,
		setDistribution,
	)
	if sampler is None:
		return {'kind': 'unknown'}
	if isinstance(sampler, basicSampler):
		return {
			'kind': 'basic',
			'variables': {
				name: _jsonSafe(list(limits))
				for name, limits in sampler.variables.items()
			},
		}
	if isinstance(sampler, definedSampler):
		variables = {}
		for name, distribution in sampler.variables.items():
			if isinstance(distribution, setDistribution):
				entry = {'type': 'set', 'vals': _jsonSafe(list(distribution.vals))}
			elif isinstance(distribution, linearDistribution):
				entry = {
					'type': 'linear',
					'limits': _jsonSafe(list(distribution.limits)),
					'density': len(distribution.vals),
				}
			elif isinstance(distribution, exponentialDistribution):
				entry = {
					'type': 'exponential',
					'limits': _jsonSafe(list(distribution.limits)),
					'density': len(distribution.vals),
					'base': getattr(distribution, '_base', 10),
				}
			else:
				entry = {
					'type': 'custom',
					'class': _classPath(distribution),
					'repr': repr(distribution),
				}
			label = getattr(distribution, '_label', None)
			if label:
				entry['label'] = label
			variables[name] = entry
		return {
			'kind': 'defined',
			'variables': variables,
			'lookup': _jsonSafe(getattr(sampler, 'lookup', {})),
		}
	return {
		'kind': 'custom',
		'class': _classPath(sampler),
		'repr': repr(sampler),
	}


def stageDefinition(stage: Any) -> dict[str, Any]:
	"""Serialise a stage's descriptive metadata (never its callables)."""
	from analysisManager.submitter import submitter
	function = getattr(stage, 'function', None)
	if isinstance(function, submitter):
		functionDescription = {
			'kind': 'submitter',
			'baseURL': getattr(function, 'baseURL', None),
			'timeout': getattr(function, 'timeout', None),
			'poll': getattr(function, 'poll', None),
			'maxWait': getattr(function, 'maxWait', None),
			'directoryMapping': _jsonSafe(getattr(function, 'directoryMapping', None)),
			'payloadKeys': sorted((getattr(function, 'payloadItems', {}) or {}).keys()),
		}
	else:
		functionDescription = _callableDescription(function)
	gate = getattr(stage, 'gate', None)
	return {
		'name': getattr(stage, 'name', None),
		'inputs': _jsonSafe(getattr(stage, 'inputs', [])),
		'outFile': getattr(stage, 'outFile', None),
		'hasGate': bool(getattr(stage, 'gateCheck', False)),
		'gate': _callableDescription(gate) if getattr(stage, 'gateCheck', False) else None,
		'function': functionDescription,
	}


def _routineType(routine: Any) -> str:
	from analysisManager.routines import (
		optimiseRoutine,
		searchRoutine,
		surrogateRoutine,
	)
	if isinstance(routine, searchRoutine):
		return 'search'
	if isinstance(routine, optimiseRoutine):
		return 'optimise'
	if isinstance(routine, surrogateRoutine):
		return 'surrogate'
	return 'unknown'


def _idsFromFrame(frame: Optional[pd.DataFrame]) -> list[str]:
	if frame is None or 'ID' not in getattr(frame, 'columns', []):
		return []
	return [str(value) for value in frame['ID'].dropna().tolist()]


def routineDefinition(
	routine: Any,
	callKwargs: Optional[dict[str, Any]] = None,
	status: str = 'pending',
) -> dict[str, Any]:
	"""Build the descriptive definition for one routine."""
	definition: dict[str, Any] = {
		'schemaVersion': SCHEMA_VERSION,
		'type': _routineType(routine),
		'name': getattr(routine, 'name', None),
		'status': status,
		'configuration': _jsonSafe(getattr(routine, 'configuration', {}) or {}),
		'sampler': samplerDefinition(getattr(routine, 'sampler', None)),
		'call': {'kwargs': _jsonSafe(callKwargs or {})},
	}
	frame = getattr(routine, 'df', None)
	definition['ids'] = _idsFromFrame(frame)
	if definition['type'] == 'search':
		definition['search'] = {
			'method': getattr(routine, 'method', None),
			'density': _jsonSafe(getattr(routine, 'density', None)),
			'candidateCount': 0 if frame is None else len(frame),
			'ids': _idsFromFrame(frame),
		}
	elif definition['type'] == 'optimise':
		configuration = getattr(routine, 'routineConfiguration', {}) or {}
		definition['constructor'] = {
			key: _describeValue(value) for key, value in configuration.items()
		}
		definition['objectives'] = {
			'count': getattr(routine, 'nObj', None),
			'columns': [
				column for column in getattr(frame, 'columns', [])
				if column.startswith('F_')
			],
		}
		constraintColumns = list(getattr(routine, 'constraintColumns', []) or [])
		definition['constraints'] = {
			'count': len(constraintColumns),
			'columns': constraintColumns,
		}
	elif definition['type'] == 'surrogate':
		candidates = getattr(routine, 'candidates', None)
		definition['surrogate'] = {
			'targetOutputs': _jsonSafe(getattr(routine, 'targetOutputs', [])),
			'startDensity': getattr(routine, 'startDensity', None),
			'aTol': getattr(routine, 'aTol', None),
			'rTol': getattr(routine, 'rTol', None),
			'method': getattr(routine, 'method', None),
			'validation_fraction': getattr(routine, 'validation_fraction', None),
			'error_check_interval': getattr(routine, 'error_check_interval', None),
			'inputNames': _jsonSafe(getattr(routine, 'inputNames', [])),
			'model': _describeValue(getattr(routine, 'modelFactory', None)),
			'error': _jsonSafe(getattr(routine, 'error', None)),
			'candidateIds': _idsFromFrame(candidates),
		}
	return definition


# ---------------------------------------------------------------------------
# Capture post-run state
# ---------------------------------------------------------------------------

def _idForX(routine: Any, x: Any) -> Optional[str]:
	problem = getattr(routine, 'problem', None)
	if problem is not None and hasattr(problem, 'idForX'):
		try:
			found = problem.idForX(x)
			if found:
				return str(found)
		except Exception:
			pass
	sampler = getattr(routine, 'sampler', None)
	names = list(getattr(sampler, 'variables', {}) or {})
	if not names:
		return None
	try:
		if isinstance(x, dict):
			data = {name: x[name] for name in names}
		else:
			data = {name: x[index] for index, name in enumerate(names)}
		return str(hashRow(data, **getattr(routine, 'configuration', {}) or {}))
	except Exception:
		return None


def _populationIds(
	routine: Any,
	population: Any,
	dedupe: bool = True,
) -> list[str]:
	if population is None:
		return []
	ids = []
	for individual in population:
		found = _idForX(routine, getattr(individual, 'X', None))
		if found:
			ids.append(found)
	return _dedupe(ids) if dedupe else ids


def _populationValues(population: Any, name: str) -> list[Any]:
	try:
		values = population.get(name)
	except Exception:
		return []
	if values is None:
		return []
	return _jsonSafe(np.asarray(values).tolist())


def _frontIds(
	ids: list[str],
	objectives: list[Any],
	constraints: list[Any],
) -> list[str]:
	if not ids or not objectives:
		return []
	fValues = np.asarray(objectives, dtype=float)
	if fValues.ndim == 1:
		fValues = fValues.reshape(-1, 1)
	if len(fValues) != len(ids):
		return []
	if constraints:
		gValues = np.asarray(constraints, dtype=float)
		if gValues.ndim == 1:
			gValues = gValues.reshape(-1, 1)
		feasible = np.all(gValues <= 0, axis=1)
	else:
		feasible = np.ones(len(ids), dtype=bool)
	if not feasible.any():
		return []
	fronts = NonDominatedSorting().do(fValues[feasible])
	if not len(fronts):
		return []
	return [ids[index] for index in np.asarray(fronts[0], dtype=int)]


def _captureHistory(routine: Any) -> list[dict[str, Any]]:
	result = getattr(routine, 'result', None)
	snapshots = getattr(result, 'history', None) or []
	if not snapshots:
		algorithm = getattr(result, 'algorithm', None)
		snapshots = getattr(algorithm, 'history', None) or []
	records = []
	for generation, snapshot in enumerate(snapshots):
		record: dict[str, Any] = {'generation': generation}
		for label, attribute in (('population', 'pop'), ('offspring', 'off')):
			population = getattr(snapshot, attribute, None)
			if population is None:
				continue
			ids = _populationIds(routine, population, dedupe=False)
			objectives = _populationValues(population, 'F')
			constraints = _populationValues(population, 'G')
			record[label] = {
				'ids': ids,
				'F': objectives,
				'G': constraints,
				'CV': _populationValues(population, 'CV'),
				'front_ids': _frontIds(ids, objectives, constraints),
			}
		records.append(record)
	return records


def _pymooDetails(routine: Any) -> dict[str, Any]:
	"""Describe the effective pymoo configuration used by an optimisation."""
	algorithm = getattr(routine, 'algorithm', None)
	configuration = getattr(routine, 'routineConfiguration', {}) or {}
	seed = getattr(algorithm, 'seed', None)
	if seed is None:
		seed = configuration.get('seed')
	result = getattr(routine, 'result', None)
	details: dict[str, Any] = {
		'algorithm': _classPath(algorithm) if algorithm is not None else None,
		'pop_size': getattr(algorithm, 'pop_size', None),
		'n_offsprings': getattr(algorithm, 'n_offsprings', None),
		'n_gen': configuration.get('n_gen'),
		'seed': seed,
		'termination': _describeValue(getattr(algorithm, 'termination', None)),
		'survival': _describeValue(getattr(algorithm, 'survival', None)),
		'mating': _describeValue(getattr(algorithm, 'mating', None)),
		'eliminate_duplicates': _describeValue(
			getattr(algorithm, 'eliminate_duplicates', None)),
		'save_history': bool(getattr(result, 'history', None))
		or bool(getattr(algorithm, 'save_history', False)),
	}
	if 'sampling' in configuration:
		details['sampling'] = _describeValue(configuration['sampling'])
	return details


def _paretoSummary(
	frame: pd.DataFrame,
	fColumns: list[str],
	gColumns: list[str],
	finalIds: list[str],
) -> dict[str, Any]:
	summary = {
		'definition': 'nondominated among feasible rows; rank 0 is the front',
		'final_ids': [],
		'archive_ids': [],
		'feasible_ids': [],
		'infeasible_ids': [],
	}
	if frame is None or not len(frame) or not fColumns:
		return summary
	ids = [str(value) for value in frame['ID'].tolist()]
	fValues = frame.loc[:, fColumns].to_numpy(dtype=float)
	if gColumns:
		gValues = frame.loc[:, gColumns].to_numpy(dtype=float)
		feasible = np.all(gValues <= 0, axis=1)
	else:
		feasible = np.ones(len(frame), dtype=bool)
	summary['feasible_ids'] = [ids[i] for i in np.flatnonzero(feasible)]
	summary['infeasible_ids'] = [ids[i] for i in np.flatnonzero(~feasible)]
	if feasible.any():
		fronts = NonDominatedSorting().do(fValues[feasible])
		if len(fronts):
			summary['archive_ids'] = [
				summary['feasible_ids'][index]
				for index in np.asarray(fronts[0], dtype=int)
			]
	if finalIds:
		finalSet = set(finalIds)
		finalIndices = [
			index for index, ID in enumerate(ids)
			if ID in finalSet and feasible[index]
		]
		if finalIndices:
			fronts = NonDominatedSorting().do(fValues[finalIndices])
			if len(fronts):
				summary['final_ids'] = [
					ids[finalIndices[index]]
					for index in np.asarray(fronts[0], dtype=int)
				]
	return summary


def captureRoutine(
	routine: Any,
	resultFrame: Optional[pd.DataFrame] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
	"""Return ``(definitionUpdates, historyRecords)`` for a completed routine."""
	from analysisManager.routines import optimiseRoutine
	frame = resultFrame if resultFrame is not None else getattr(routine, 'df', None)
	if not isinstance(routine, optimiseRoutine):
		if _routineType(routine) == 'search':
			return ({
				'search': {
					'method': getattr(routine, 'method', None),
					'density': _jsonSafe(getattr(routine, 'density', None)),
					'candidateCount': 0 if frame is None else len(frame),
					'ids': _idsFromFrame(frame),
				},
				'ids': _idsFromFrame(frame),
			}, [])
		if _routineType(routine) == 'surrogate':
			existing = routineDefinition(routine)['surrogate']
			existing['ids'] = _idsFromFrame(frame)
			existing['candidateIds'] = _idsFromFrame(getattr(routine, 'candidates', None))
			existing['error'] = _jsonSafe(getattr(routine, 'error', None))
			return ({'surrogate': existing, 'ids': _idsFromFrame(frame)}, [])
		return ({'ids': _idsFromFrame(frame)}, [])

	fColumns = [
		column for column in getattr(frame, 'columns', [])
		if column.startswith('F_')
	]
	gColumns = [
		column for column in getattr(frame, 'columns', [])
		if column.startswith('G_')
	]
	result = getattr(routine, 'result', None)
	finalIds = _populationIds(routine, getattr(result, 'pop', None)) if result else []
	optIds = _populationIds(routine, getattr(result, 'opt', None)) if result else []
	nIter = getattr(result, 'n_iter', None)
	if nIter is None:
		nIter = getattr(getattr(result, 'algorithm', None), 'n_iter', None)
	updates = {
		'ids': _idsFromFrame(frame),
		'objectives': {'count': len(fColumns), 'columns': fColumns},
		'constraints': {'count': len(gColumns), 'columns': gColumns},
		'pymoo': _pymooDetails(routine),
		'result': {
			'n_iter': nIter,
			'success': getattr(result, 'success', None),
			'message': getattr(result, 'message', None),
			'exec_time': getattr(result, 'exec_time', None),
			'pymoo_opt_ids': optIds,
			'final_population_ids': finalIds,
		},
		'pareto': _paretoSummary(frame, fColumns, gColumns, finalIds),
	}
	return updates, _captureHistory(routine)


# ---------------------------------------------------------------------------
# Atomic file helpers
# ---------------------------------------------------------------------------

def atomicWrite(path: Path, data: bytes) -> None:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_name(path.name + '.tmp')
	with open(temporary, 'wb') as handle:
		handle.write(data)
		handle.flush()
		os.fsync(handle.fileno())
	os.replace(temporary, path)


def writeJson(path: Path, payload: Any) -> None:
	atomicWrite(path, json.dumps(_jsonSafe(payload), indent=2).encode('utf-8'))


def readJson(path: Path) -> Optional[dict[str, Any]]:
	try:
		with open(path, 'r', encoding='utf-8') as handle:
			value = json.load(handle)
	except (OSError, json.JSONDecodeError):
		return None
	return value if isinstance(value, dict) else None


def writeResultsCSV(path: Path, frame: pd.DataFrame) -> None:
	atomicWrite(path, frame.to_csv(index=False).encode('utf-8'))


def readResultsCSV(path: Path) -> pd.DataFrame:
	frame = pd.read_csv(path)
	if 'ID' in frame.columns:
		frame['ID'] = frame['ID'].astype(str)
	if 'pass' in frame.columns:
		frame['pass'] = frame['pass'].fillna('')
	return frame


def writeHistory(path: Path, records: list[dict[str, Any]]) -> None:
	lines = [json.dumps(_jsonSafe(record)) for record in records]
	atomicWrite(path, ('\n'.join(lines) + ('\n' if lines else '')).encode('utf-8'))


def readHistory(path: Path) -> list[dict[str, Any]]:
	if not path.is_file():
		return []
	records = []
	with open(path, 'r', encoding='utf-8') as handle:
		for line in handle:
			line = line.strip()
			if not line:
				continue
			try:
				records.append(json.loads(line))
			except json.JSONDecodeError:
				continue
	return records


# ---------------------------------------------------------------------------
# Writing the live run's archive
# ---------------------------------------------------------------------------

def routineDirectoryName(index: int, routine: Any) -> str:
	return '{:03d}-{}'.format(index, _routineType(routine))


def runManifestPath(basePath: Path) -> Path:
	return Path(basePath) / RUN_JSON


def routinePath(basePath: Path, index: int, routine: Any) -> Path:
	return Path(basePath) / ROUTINES_DIR / routineDirectoryName(index, routine)


def writeRunManifest(manager: Any) -> dict[str, Any]:
	"""Create or refresh ``run.json`` for a live run manager."""
	basePath = Path(manager.basePath)
	path = runManifestPath(basePath)
	existing = readJson(path) or {}
	now = _utcNow()
	entries = []
	for index, routine in enumerate(getattr(manager, 'routines', [])):
		old = next(
			(entry for entry in existing.get('routines', [])
			 if entry.get('index') == index),
			{},
		)
		entries.append({
			'index': index,
			'type': _routineType(routine),
			'name': getattr(routine, 'name', None),
			'path': str(Path(ROUTINES_DIR) / routineDirectoryName(index, routine)),
			'status': old.get('status', 'pending'),
		})
	manifest = {
		'schemaVersion': SCHEMA_VERSION,
		'kind': 'analysisManager.run',
		'name': getattr(manager, 'name', basePath.name),
		'createdAt': existing.get('createdAt', now),
		'updatedAt': now,
		'configuration': _jsonSafe(getattr(manager, 'configuration', {}) or {}),
		'configurationHash': getattr(manager, '_configHash', ''),
		'versions': _versions(),
		'stages': [stageDefinition(stage) for stage in getattr(manager, 'stages', [])],
		'routines': entries,
		'warnings': list(getattr(manager, 'archiveWarnings', []) or []),
	}
	writeJson(path, manifest)
	return manifest


def _updateManifestRoutine(manager: Any, index: int, updates: dict[str, Any]) -> None:
	basePath = Path(manager.basePath)
	path = runManifestPath(basePath)
	manifest = readJson(path)
	if manifest is None:
		manifest = writeRunManifest(manager)
	entries = list(manifest.get('routines', []))
	found = False
	for entry in entries:
		if entry.get('index') == index:
			entry.update(_jsonSafe(updates))
			found = True
			break
	if not found:
		entries.append(_jsonSafe(dict(updates, index=index)))
	manifest['routines'] = entries
	manifest['updatedAt'] = _utcNow()
	manifest['warnings'] = list(getattr(manager, 'archiveWarnings', []) or [])
	writeJson(path, manifest)
	manager.manifest = manifest


def _warn(manager: Any, message: str) -> None:
	warnings = getattr(manager, 'archiveWarnings', None)
	if warnings is None:
		warnings = []
		manager.archiveWarnings = warnings
	warnings.append(message)
	if getattr(manager, '_verbose', False):
		print('Archive warning: {}'.format(message))


def beginRoutine(
	manager: Any,
	routine: Any,
	index: int,
	callKwargs: Optional[dict[str, Any]] = None,
) -> None:
	"""Write a routine definition before it runs, so interrupted runs are describable."""
	try:
		path = routinePath(manager.basePath, index, routine)
		definition = routineDefinition(routine, callKwargs, status='running')
		writeJson(path / DEFINITION_JSON, definition)
		_updateManifestRoutine(manager, index, {
			'type': _routineType(routine),
			'name': getattr(routine, 'name', None),
			'path': str(Path(ROUTINES_DIR) / routineDirectoryName(index, routine)),
			'status': 'running',
		})
	except Exception as error:
		_warn(manager, 'could not begin routine archive: {}'.format(error))


def finishRoutine(
	manager: Any,
	routine: Any,
	index: int,
	resultFrame: pd.DataFrame,
	callKwargs: Optional[dict[str, Any]] = None,
) -> None:
	"""Persist a completed routine's definition, results and history."""
	try:
		path = routinePath(manager.basePath, index, routine)
		if resultFrame is None:
			resultFrame = getattr(routine, 'df', None)
		if resultFrame is None:
			resultFrame = pd.DataFrame()
		updates, history = captureRoutine(routine, resultFrame)
		definition = routineDefinition(routine, callKwargs, status='complete')
		definition.update(updates)
		writeResultsCSV(path / RESULTS_CSV, resultFrame)
		if history:
			writeHistory(path / HISTORY_JSONL, history)
		writeJson(path / DEFINITION_JSON, definition)
		_updateManifestRoutine(manager, index, {'status': 'complete'})
	except Exception as error:
		_warn(manager, 'could not finish routine archive: {}'.format(error))


def failRoutine(
	manager: Any,
	routine: Any,
	index: int,
	error: str,
	callKwargs: Optional[dict[str, Any]] = None,
) -> None:
	"""Record a routine failure without stopping the archive of other routines."""
	try:
		path = routinePath(manager.basePath, index, routine)
		definition = routineDefinition(routine, callKwargs, status='failed')
		definition['error'] = str(error)
		writeJson(path / DEFINITION_JSON, definition)
		_updateManifestRoutine(manager, index, {'status': 'failed'})
	except Exception as archiveError:
		_warn(manager, 'could not record routine failure: {}'.format(archiveError))


# ---------------------------------------------------------------------------
# Reading an archive
# ---------------------------------------------------------------------------

class archivedRoutine(object):
	"""A read-only routine record loaded from an archive."""

	def __init__(
		self,
		index: int,
		type: str,
		name: Optional[str],
		definition: Optional[dict[str, Any]],
		df: Optional[pd.DataFrame],
		history: Optional[list[dict[str, Any]]] = None,
		sourcePath: Optional[Path] = None,
		status: str = 'unknown',
	) -> None:
		self.index = index
		self.type = type
		self.name = name
		self.definition = definition or {}
		self.df = df if df is not None else pd.DataFrame()
		self.status = status
		self.sourcePath = Path(sourcePath) if sourcePath is not None else None
		self._history = history or []

	@property
	def ids(self) -> list[str]:
		return _idsFromFrame(self.df)

	@property
	def sampler(self) -> dict[str, Any]:
		return self.definition.get('sampler', {})

	@property
	def search(self) -> dict[str, Any]:
		return self.definition.get('search', {})

	@property
	def pareto(self) -> dict[str, Any]:
		return self.definition.get('pareto', {})

	def paretoIds(self) -> list[str]:
		"""IDs on the Pareto front of the final optimisation population."""
		return list(self.pareto.get('final_ids', []) or [])

	def archiveParetoIds(self) -> list[str]:
		"""IDs on the Pareto front of all feasible evaluations in the archive."""
		return list(self.pareto.get('archive_ids', []) or [])

	def history(self) -> list[dict[str, Any]]:
		return list(self._history)

	def toDict(self) -> dict[str, Any]:
		return {
			'index': self.index,
			'type': self.type,
			'name': self.name,
			'status': self.status,
			'definition': self.definition,
			'rowCount': len(self.df),
			'ids': self.ids,
		}

	def __repr__(self) -> str:
		return 'archivedRoutine(index={}, type={!r}, name={!r})'.format(
			self.index, self.type, self.name)


def _designPointRow(basePath: Path, ID: str) -> Optional[dict[str, Any]]:
	inputsPath = Path(basePath) / ID / 'inputs.json'
	if not inputsPath.is_file():
		return None
	inputs = readJson(inputsPath)
	if inputs is None:
		return None
	row = dict(inputs)
	resultsPath = Path(basePath) / ID / 'results.json'
	results = readJson(resultsPath) if resultsPath.is_file() else None
	if results:
		row.update(results)
	elif 'pass' not in row:
		row['pass'] = ''
	row.setdefault('ID', ID)
	return row


def _frameFromIds(basePath: Path, ids: list[str]) -> pd.DataFrame:
	rows = []
	for ID in ids:
		row = _designPointRow(basePath, ID)
		if row is not None:
			rows.append(row)
	return pd.DataFrame(rows) if rows else pd.DataFrame()


def _loadLegacy(basePath: Path, warnings: list[str]) -> list[archivedRoutine]:
	ids = sorted(
		path.parent.name for path in Path(basePath).glob('*/inputs.json')
	)
	frame = _frameFromIds(basePath, ids)
	if 'pass' not in frame.columns and len(frame):
		frame['pass'] = ''
	warnings.append(
		'No run.json found; loaded legacy per-design-point data only. '
		'Routine definitions, sampling density and Pareto metadata are unavailable.'
	)
	return [archivedRoutine(
		index=0,
		type='unknown',
		name='Legacy archive (routine metadata unavailable)',
		definition={
			'schemaVersion': SCHEMA_VERSION,
			'type': 'unknown',
			'name': 'Legacy archive (routine metadata unavailable)',
			'legacy': True,
		},
		df=frame,
		history=[],
		sourcePath=basePath,
		status='unknown',
	)]


def loadRunManager(
	managerClass: Any,
	path: Any,
	loadHistory: bool = True,
	verify: bool = False,
) -> Any:
	"""Load a read-only run manager from an archive directory."""
	basePath = Path(path)
	if not basePath.is_dir():
		raise FileNotFoundError('Run archive not found: {}'.format(basePath))
	warnings: list[str] = []
	manifest = readJson(runManifestPath(basePath))
	if manifest is not None:
		warnings.extend(manifest.get('warnings', []) or [])
	if manifest is None:
		records = _loadLegacy(basePath, warnings)
		manifest = {
			'schemaVersion': SCHEMA_VERSION,
			'kind': 'analysisManager.run',
			'name': basePath.name,
			'configuration': {},
			'configurationHash': '',
			'stages': [],
			'routines': [
				{'index': 0, 'type': 'unknown', 'name': records[0].name,
				 'path': '', 'status': 'unknown'}
			],
			'legacy': True,
		}
	else:
		version = manifest.get('schemaVersion', SCHEMA_VERSION)
		if isinstance(version, int) and version > SCHEMA_VERSION:
			raise ValueError(
				'Run archive schema {} is newer than supported schema {}'.format(
					version, SCHEMA_VERSION)
			)
		records = []
		entries = sorted(
			manifest.get('routines', []),
			key=lambda entry: entry.get('index', 0),
		)
		for entry in entries:
			index = int(entry.get('index', len(records)))
			routineType = entry.get('type', 'unknown')
			routineDir = (
				basePath / entry['path'] if entry.get('path')
				else basePath / ROUTINES_DIR / '{:03d}-{}'.format(index, routineType)
			)
			definition = readJson(routineDir / DEFINITION_JSON) or {}
			resultsPath = routineDir / RESULTS_CSV
			if resultsPath.is_file():
				frame = readResultsCSV(resultsPath)
			else:
				warnings.append(
					'routine {} ({}) has no results.csv; reconstructed from '
					'per-design-point files where possible'.format(
						index, routineType)
				)
				frame = _frameFromIds(basePath, [
					str(ID) for ID in definition.get('ids', [])
				])
			history = readHistory(routineDir / HISTORY_JSONL) if loadHistory else []
			records.append(archivedRoutine(
				index=index,
				type=definition.get('type', routineType),
				name=definition.get('name') or entry.get('name'),
				definition=definition,
				df=frame,
				history=history,
				sourcePath=routineDir,
				status=entry.get('status', definition.get('status', 'unknown')),
			))

	configuration = manifest.get('configuration')
	if configuration is None:
		configHash = manifest.get('configurationHash', '')
		configuration = readJson(basePath / 'config-{}.json'.format(configHash)) or {}

	frames = []
	for record in records:
		local = record.df.copy(deep=True)
		local['Routine'] = record.name
		frames.append(local)
	frame = pd.concat(frames, axis=0, ignore_index=True) if frames else pd.DataFrame()

	if verify:
		known = set()
		for record in records:
			for ID in record.ids:
				if ID in known:
					continue
				known.add(ID)
				if not (basePath / ID / 'inputs.json').is_file():
					warnings.append('missing per-design-point inputs for ID {}'.format(ID))

	manager = managerClass.__new__(managerClass)
	manager._verbose = False
	manager.stages = manifest.get('stages', [])
	manager.routines = records
	manager.name = manifest.get('name', basePath.name)
	manager.df = frame
	manager.configuration = configuration or {}
	manager._configHash = manifest.get('configurationHash', '')
	manager.basePath = basePath
	manager.archivePath = basePath
	manager.archiveWarnings = warnings
	manager.manifest = manifest
	manager.isArchive = True
	return manager
