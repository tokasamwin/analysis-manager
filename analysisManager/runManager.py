from analysisManager import config
from analysisManager import archive as _archive
from analysisManager.utils import getDpInputs, hashRow
from shutil import rmtree as removeFolder
from json import dump
from pathlib import Path
from copy import copy
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import pandas as pd

from analysisManager.stages import stage as _stage

dataDir: Path = Path(config['path']['dataDir'])

'''
This module contains tools to conduct analysis, including two separate tools for conducting analysis: a "searcher" class for conducting a search over pre-defined design points, and an "optimiser" class for optimising within a design space. Both of these are used to conduct analysis, which is defined by "stage" classes. Stages are used to create, run and manage multistaged analysis.

'''

class runManager(object):
	def __init__(
		self,
		stages: Sequence[_stage],
		routines: Sequence[Any],
		name: str = 'Default',
		configuration: Optional[dict[str, Any]] = None,
		verbose: bool = True,
	) -> None:
		self._verbose: bool = verbose
		self.stages: Sequence[_stage] = stages
		self.routines: Sequence[Any] = routines
		self.name: str = name
		self.df: pd.DataFrame = pd.DataFrame()
		self.archiveWarnings: list[str] = []
		self.isArchive: bool = False
		if configuration:
			self.configuration: dict[str, Any] = configuration
		else:
			self.configuration = {}
		if configuration:
			self._configHash: str = hashRow(self.configuration)
		else:
			self._configHash = ''
		self.basePath: Path = dataDir / self.name
		if not(self.basePath.is_dir()): self.basePath.mkdir(parents=True)
		fname = self.basePath / 'config-{}.json'.format(self._configHash)
		with open(fname,'w') as f:
			dump(self.configuration,f,indent=4)
		try:
			self.manifest = _archive.writeRunManifest(self)
		except Exception as error:
			self.archiveWarnings.append(
				'could not write run manifest: {}'.format(error)
			)
	
	@classmethod
	def fromArchive(
		cls,
		path: Union[str, Path],
		loadHistory: bool = True,
		verify: bool = False,
	) -> 'runManager':
		'''Load a read-only run manager from an archived run folder.

		The archive must contain the run-scoped metadata written by newer
		runManagers (``run.json`` and ``routines/``). Legacy archives fall back
		to the per-design-point ``inputs.json``/``results.json`` files, but
		cannot recover routine definitions or Pareto metadata.
		'''
		return _archive.loadRunManager(
			cls,
			path,
			loadHistory=loadHistory,
			verify=verify,
		)

	def _assertLive(self) -> None:
		if getattr(self, 'isArchive', False):
			raise RuntimeError(
				'This runManager was loaded from an archive and is read-only'
			)

	def getRoutine(self, key: Union[int, str]) -> Any:
		'''Return a routine record by index, name, or routine type.'''
		if isinstance(key, int):
			return self.routines[key]
		for routine in self.routines:
			if getattr(routine, 'name', None) == key:
				return routine
			if getattr(routine, 'type', None) == key:
				return routine
		raise KeyError('Unknown routine: {}'.format(key))

	def runDP(
		self,
		row: Union[pd.Series, dict[str, Any]],
		runText: Optional[str] = None,
	) -> dict[str, Any]:
		self._assertLive()
		ID = row['ID']
		results = {}
		localPath = self.basePath / ID
		if not(localPath.is_dir()):
			localPath.mkdir()
		dictToDump = copy(dict(row))
		if self._configHash:
			dictToDump['configuration ID'] = self._configHash
		with open(localPath / 'inputs.json','w') as f:
			dump(dictToDump,f)
		for n,stage in enumerate(self.stages):
			args = getDpInputs(row,inputs = stage.inputs)
			nwd = self.basePath / ID / stage.name
			if not(nwd.is_dir()): nwd.mkdir(parents=True)
			files = list(nwd.glob(stage.outFile))
			if files:
				outFile = files[0]
			else:
				outFile = None
			if runText:
				localText = runText + ' | Stage {} of {} ({})'.format(n+1,len(self.stages),ID)
				if self._verbose: print(localText)
			if stage.gate(row):
				result = stage(*args,path=nwd,outFile=outFile,config = self.configuration)
				result['pass'] = result.get('pass',stage.name)
				row = row.to_dict()
				row.update(result)
				row = pd.Series(row)
				results.update(result)
			else:
				return {'pass':''}
		with open(localPath / 'results.json','w') as f:
			dump(results,f,indent=4)
		return results

	def _routineIndex(self, routine: Any) -> int:
		for index, candidate in enumerate(self.routines):
			if candidate is routine:
				return index
		return -1

	def _runRoutine(
		self,
		routine: Any,
		index: int,
		workers: Any = None,
		**kwargs: Any,
	) -> None:
		self._assertLive()
		if index < 0:
			index = len(self.routines)
		_archive.beginRoutine(self, routine, index, kwargs)
		try:
			resultFrame = routine(self.runDP, workers=workers, **kwargs)
		except BaseException as error:
			_archive.failRoutine(self, routine, index, repr(error), kwargs)
			raise
		_archive.finishRoutine(self, routine, index, resultFrame, kwargs)
		localDF = resultFrame.copy(deep=True)
		localDF['Routine'] = routine.name
		self.df = pd.concat([self.df,localDF],axis=0,ignore_index=True).reset_index(drop=True)

	def runRoutine(
		self,
		routine: Any,
		workers: Any = None,
		**kwargs: Any,
	) -> None:
		self._runRoutine(routine, self._routineIndex(routine), workers, **kwargs)

	def runRoutines(self, **kwargs: Any) -> None:
		for index, routine in enumerate(self.routines):
			self._runRoutine(routine, index, **kwargs)
	
	def trimIDs(self, *IDs: str) -> None:
		self._assertLive()
		for ID in IDs:
			folder = self.basePath / ID
			if folder.is_dir():
				removeFolder(folder)

if __name__ == '__main__':
	from analysisManager import stage, basicSampler, optimiseRoutine

	def fun1(
		depth: Union[int, float],
		width: Union[int, float],
		**kwargs: Any,
	) -> dict[str, Union[int, float]]:
		return {'area':depth*width}
	stage1: stage = stage(fun1,args=['depth','width'],name='area')
	stageGate: Callable[[pd.Series], bool] = lambda row: row['area']>10

	def fun2(
		depth: Union[int, float],
		width: Union[int, float],
		height: Union[int, float],
		**kwargs: Any,
	) -> dict[str, Union[int, float]]:
		return {'volume':depth*width*height}
	stage2: stage = stage(fun2,args = ['depth','width','height'],gate = stageGate)
	stages: list[stage] = [stage1,stage2]
	resultTargetFunctions: dict[str, Callable[[float], float]] = {
		'volume':lambda v: -v,
		'area': lambda a: a
	}
	from numpy import inf
	targetFunction: Callable[[dict[str, Any]], Tuple[float, float]] = (
		lambda row: (row.get('volume',inf),-row.get('area',-inf))
	)
	sampler: basicSampler = basicSampler(depth=(1,10),width=(2,5),height=(0.1,8))
	optimiser: optimiseRoutine = optimiseRoutine(
		targetFunction=targetFunction,
		sampler=sampler,
	)
	runner: runManager = runManager(stages=stages,routines=[optimiser],name='testRun')