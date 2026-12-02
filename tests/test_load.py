def test_shape(df):
    assert df.shape == (2000, 17)


def test_target_column(df):
    assert "y" in df.columns
