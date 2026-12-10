import pandera.pandas as pa
from pandera.typing import Series


class CalendarSchema(pa.DataFrameModel):
    date: Series[str] = pa.Field(nullable=False)
    wm_yr_wk: Series[int] = pa.Field(ge=11101, nullable=False)
    weekday: Series[str] = pa.Field(nullable=False)
    wday: Series[int] = pa.Field(ge=1, le=7)
    month: Series[int] = pa.Field(ge=1, le=12)
    year: Series[int] = pa.Field(ge=2011, le=2017)
    d: Series[str] = pa.Field(str_matches=r"d_\d+$", unique=True)
    event_name_1: Series[str] = pa.Field(nullable=True)
    event_type_1: Series[str] = pa.Field(nullable=True)
    event_name_2: Series[str] = pa.Field(nullable=True)
    event_type_2: Series[str] = pa.Field(nullable=True)
    snap_CA: Series[int] = pa.Field(isin=[0, 1])
    snap_TX: Series[int] = pa.Field(isin=[0, 1])
    snap_WI: Series[int] = pa.Field(isin=[0, 1])

    class Config:
        coerce = True
        strict = "filter"


class SellPricesSchema(pa.DataFrameModel):
    store_id: Series[str] = pa.Field(nullable=False)
    item_id: Series[str] = pa.Field(nullable=False)
    wm_yr_wk: Series[int] = pa.Field(ge=11101, nullable=False)
    sell_price: Series[float] = pa.Field(gt=0.0, lt=1000.0, nullable=False)

    class Config:
        coerce = True
        strict = "filter"


class SalesEventSchema(pa.DataFrameModel):
    item_id: Series[str] = pa.Field(nullable=False)
    dept_id: Series[str] = pa.Field(nullable=False)
    cat_id: Series[str] = pa.Field(nullable=False)
    store_id: Series[str] = pa.Field(nullable=False)
    state_id: Series[str] = pa.Field(isin=["CA", "TX", "WI"], nullable=False)
    day_num: Series[int] = pa.Field(ge=1, le=2000, nullable=False)
    units_sold: Series[int] = pa.Field(ge=0, le=50000, nullable=False)

    class Config:
        coerce = True
        strict = "filter"
