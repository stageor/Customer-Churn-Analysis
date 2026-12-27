import pytest

from make_tables import start_spark


@pytest.fixture(scope="session")
def spark():
    session = start_spark()
    session.conf.set("spark.sql.shuffle.partitions", 2)
    yield session
    session.stop()
