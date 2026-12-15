from pathlib import Path

from population_config import PopulationConfig
from population_watchdog import configured_database


def test_watchdog_resolves_default_and_explicit_population_database(tmp_path):
    default = (Path(PopulationConfig.OUTPUT) / 'population.sqlite').resolve()
    assert configured_database(['python', 'population_train.py'], tmp_path) == default
    assert configured_database(
        ['python', 'population_train.py', 'runs/custom/population.sqlite'], tmp_path
    ) == (tmp_path / 'runs/custom/population.sqlite').resolve()
    assert configured_database(
        ['python', 'population_train.py', '--dry-run'], tmp_path
    ) is None
