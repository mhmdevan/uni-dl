"""Hyperparameter optimization package for Lab 3."""

from lab3_hyperparameter_optimization.config import (
    LAB3_COMPARISON_PATH,
    LAB3_GRID_RESULTS_PATH,
    LAB3_OBJECTIVE_METRIC,
    LAB3_GRID_CHECKPOINT_PATH,
    LAB3_OPTUNA_RESULTS_PATH,
    LAB3_OPTUNA_CHECKPOINT_PATH,
    LAB3_RECOMMENDED_BASE_MODEL,
    LAB3_SUMMARY_PATH,
    Lab3ExperimentConfig,
    TrialHyperparameters,
)
from lab3_hyperparameter_optimization.comparison import (
    SearchAlgorithmSummary,
    SearchComparisonResult,
    compare_search_algorithms,
)
from lab3_hyperparameter_optimization.data import (
    NewsHpoDataloaders,
    PreparedNewsHpoData,
    build_news_hpo_dataloaders,
    prepare_news_hpo_data,
)
from lab3_hyperparameter_optimization.factories import (
    create_news_model,
    create_optimizer,
)
from lab3_hyperparameter_optimization.grid_search import GridSearchResult, run_grid_search
from lab3_hyperparameter_optimization.objective import TrialObjectiveResult, evaluate_trial_objective
from lab3_hyperparameter_optimization.optuna_search import OptunaSearchResult, run_optuna_search
from lab3_hyperparameter_optimization.report import Lab3ReportArtifacts, write_lab3_reports
from lab3_hyperparameter_optimization.retrain import (
    FinalModelTrainingResult,
    retrain_best_configuration,
    retrain_best_configurations,
)
from lab3_hyperparameter_optimization.run import Lab3RunResult, run_lab3_experiment
from lab3_hyperparameter_optimization.search_space import (
    SEARCH_SPACE,
    get_search_space_size,
    iter_search_space,
    search_params_to_trial_hyperparameters,
    trial_hyperparameters_to_search_params,
)

__all__ = [
    "LAB3_OBJECTIVE_METRIC",
    "LAB3_COMPARISON_PATH",
    "LAB3_GRID_RESULTS_PATH",
    "LAB3_GRID_CHECKPOINT_PATH",
    "LAB3_OPTUNA_RESULTS_PATH",
    "LAB3_OPTUNA_CHECKPOINT_PATH",
    "LAB3_RECOMMENDED_BASE_MODEL",
    "LAB3_SUMMARY_PATH",
    "FinalModelTrainingResult",
    "GridSearchResult",
    "Lab3ReportArtifacts",
    "Lab3RunResult",
    "Lab3ExperimentConfig",
    "NewsHpoDataloaders",
    "OptunaSearchResult",
    "PreparedNewsHpoData",
    "SEARCH_SPACE",
    "SearchAlgorithmSummary",
    "SearchComparisonResult",
    "TrialObjectiveResult",
    "TrialHyperparameters",
    "build_news_hpo_dataloaders",
    "compare_search_algorithms",
    "create_news_model",
    "create_optimizer",
    "evaluate_trial_objective",
    "get_search_space_size",
    "iter_search_space",
    "prepare_news_hpo_data",
    "retrain_best_configuration",
    "retrain_best_configurations",
    "run_grid_search",
    "run_lab3_experiment",
    "run_optuna_search",
    "search_params_to_trial_hyperparameters",
    "trial_hyperparameters_to_search_params",
    "write_lab3_reports",
]
