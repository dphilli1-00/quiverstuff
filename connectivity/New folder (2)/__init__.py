"""
htb — connectivity imaging toolbox
════════════════════════════════════════
Module layout
─────────────
  params.py      BioParams, AnalysisConfig
  protocol.py    StimProtocol
  design.py      HadamardDesign
  masks.py       MaskResult, StimMask, HadamardMask, SingleCellMask,
                 RandomSubsetMask, MultiScaleHadamardMask, BlobDesign, SimplexMask
  simulator.py   SimResult, Simulator  (+ JIT kernels)
  analysis.py    OptimizeConfig, ProtocolOptimizer, PrepVariability,
                 SensitivityAnalyzer, DrugScreenSimulator
  premovie.py    PreMovieResult, BlobSet, run_widefield_sim, extract_blobs
  psp.py         PSPFit, extract_temporal_responses, fit_psps, plot_psps
  joint.py       JointConfig, JointOptimizer
"""

from htb.params    import BioParams, AnalysisConfig, recommended_block_sizes
from htb.protocol  import StimProtocol
from htb.design    import HadamardDesign
from htb.masks     import (MaskResult, StimMask,
                            HadamardMask, SingleCellMask,
                            RandomSubsetMask,
                            MultiScaleHadamardMask,
                            BlobDesign, SimplexMask)
from htb.simulator import SimResult, Simulator
from htb.analysis  import (OptimizeConfig, ProtocolOptimizer,
                            PrepVariability,
                            SensitivityAnalyzer, DEFAULT_PARAM_SWEEPS,
                            DrugScreenSimulator, DEFAULT_TREATMENTS)
from htb.premovie  import (PreMovieResult, BlobSet,
                            run_widefield_sim,
                            extract_blobs,
                            extract_blobs_from_image)
from htb.psp       import (PSPFit,
                            extract_temporal_responses,
                            fit_psps,
                            summarise_psps,
                            plot_psps)
from htb.joint     import SinglePassConfig, SinglePassOptimizer
from htb.pipeline  import PipelineConfig, ConnectivityPipeline

__all__ = [
    'BioParams', 'AnalysisConfig',
    'StimProtocol',
    'HadamardDesign',
    'MaskResult', 'StimMask', 'HadamardMask', 'SingleCellMask',
    'RandomSubsetMask', 'MultiScaleHadamardMask',
    'BlobDesign', 'SimplexMask',
    'SimResult', 'Simulator',
    'OptimizeConfig', 'ProtocolOptimizer',
    'PrepVariability',
    'SensitivityAnalyzer', 'DEFAULT_PARAM_SWEEPS',
    'DrugScreenSimulator', 'DEFAULT_TREATMENTS',
    'PreMovieResult', 'BlobSet',
    'run_widefield_sim', 'extract_blobs', 'extract_blobs_from_image',
    'PSPFit', 'extract_temporal_responses', 'fit_psps',
    'summarise_psps', 'plot_psps',
    'JointConfig', 'JointOptimizer',
]
