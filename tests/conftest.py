import pytest

from src.generate import GenConfig, Generator

SMALL = dict(n_individuals=700, n_merchants=40, n_retail_traders=5, n_wholesale_traders=3,
             n_employers=10, n_billers=5, n_cash_agents=5, n_cgnat_ips=30, n_families=40,
             n_remitters=20, n_chit_groups=3, n_dormant_legit=10, n_group_collectors=30,
             n_informal_sellers=30,
             rings_per_typology=2, days=60)


@pytest.fixture(scope="session")
def small_cfg():
    return GenConfig(**SMALL)


@pytest.fixture(scope="session")
def frames(small_cfg):
    return Generator(small_cfg).run()
