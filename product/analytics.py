from decimal import Decimal, InvalidOperation, localcontext
import re

FORMULAS={
    "gross_margin": (("revenue","cost_of_goods_sold"),"100 × (revenue − COGS) / revenue","%"),
    "net_margin": (("net_income","revenue"),"100 × net income / revenue","%"),
    "current_ratio": (("current_assets","current_liabilities"),"current assets / current liabilities","x"),
    "debt_to_equity": (("total_debt","equity"),"total debt / equity","x"),
    "return_on_equity": (("net_income","average_equity"),"100 × net income / average equity","%"),
    "growth": (("prior","current"),"100 × (current − prior) / prior","%"),
    "cagr": (("start","end","years"),"100 × ((end / start)^(1 / years) − 1)","%"),
    "roi": (("gain","cost"),"100 × (gain − cost) / cost","%"),
    "working_capital": (("current_assets","current_liabilities"),"current assets − current liabilities",""),
    "free_cash_flow": (("operating_cash_flow","capital_expenditure"),"operating cash flow − capital expenditure",""),
}


def decimal(value):
    s=str(value).strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?",s):
        raise ValueError(f"Not a decimal number: {s[:60]}")
    try:
        n=Decimal(s)
    except InvalidOperation as e:
        raise ValueError("Invalid decimal") from e
    if not n.is_finite() or len(n.as_tuple().digits)>40 or abs(n.adjusted())>100:
        raise ValueError("Number outside supported range")
    return n


def fmt(n):
    s=format(n,"f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def calculate(kind, values):
    if kind not in FORMULAS:
        raise ValueError("Unknown calculation")
    keys,formula,unit=FORMULAS[kind]
    if set(values)!=set(keys):
        raise ValueError("Required inputs: "+", ".join(keys))
    x=[decimal(values[k]) for k in keys]
    with localcontext() as ctx:
        ctx.prec=34
        a,b=x[:2]
        if kind in ("gross_margin","growth","cagr") and a<=0:
            raise ValueError("Starting value or revenue must be positive")
        if kind in ("net_margin","current_ratio","debt_to_equity","return_on_equity","roi") and b<=0:
            raise ValueError("Denominator must be positive")
        if kind=="cagr" and (b<=0 or x[2]<=0):
            raise ValueError("Ending value and years must be positive")
        if kind=="gross_margin": n=100*(a-b)/a
        elif kind in ("net_margin","return_on_equity"): n=100*a/b
        elif kind in ("current_ratio","debt_to_equity"): n=a/b
        elif kind=="growth": n=100*(b-a)/a
        elif kind=="cagr": n=100*((b/a)**(1/x[2])-1)
        elif kind=="roi": n=100*(a-b)/b
        else: n=a-b
        return {"formula":formula,"value":fmt(n),"unit":unit,"inputs":{k:str(v) for k,v in zip(keys,x)}}


def table_number(s):
    s=s.strip()
    if not s:
        return None
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?",s):
        s=s.replace(",","")
    try:
        return decimal(s)
    except ValueError:
        return None


def aggregate(store, table_id, column, operation, group_by=None):
    """Fixed, parameterized DuckDB queries; never execute model/user SQL."""
    import duckdb
    table,headers,rows=store.table(table_id)
    if column not in headers or (group_by is not None and group_by not in headers):
        raise ValueError("Unknown column")
    if operation not in ("sum","mean","min","max","count"):
        raise ValueError("Unknown aggregation")
    ci=headers.index(column)
    gi=headers.index(group_by) if group_by is not None else None
    data=[]; rejected=[]
    for num,row in rows:
        value=table_number(row[ci])
        # Decimal(38,12) is exact for accepted values. Never silently round.
        if operation!="count" and (value is None or value.adjusted()>=26 or
                (value and value.as_tuple().exponent < -12)):
            rejected.append(num); continue
        if operation=="count" and not row[ci].strip():
            rejected.append(num); continue
        data.append((num,row[gi] if gi is not None else "All rows",str(value) if operation!="count" else "0"))
    if not data:
        raise ValueError("No usable cells")
    with duckdb.connect(":memory:",config={"enable_external_access":"false","threads":"2","memory_limit":"128MB"}) as con:
        con.execute("CREATE TABLE cells(row_num INTEGER, grp VARCHAR, val DECIMAL(38,12))")
        con.executemany("INSERT INTO cells VALUES (?, ?, ?)",data)
        # AVG in DuckDB returns floating point; calculate exact decimal mean from SUM and COUNT.
        expr={"sum":"sum(val)","mean":"sum(val)","min":"min(val)","max":"max(val)","count":"count(*)"}[operation]
        results=con.execute(f"SELECT grp,{expr},count(*),list(row_num ORDER BY row_num) FROM cells GROUP BY grp ORDER BY grp").fetchall()
    if len(results)>200:
        raise ValueError("Too many groups; choose a lower-cardinality grouping column")
    with localcontext() as ctx:
        ctx.prec=34
        return {"document":table["document"],"sheet":table["name"],"column":column,
            "group_by":group_by,"operation":operation,"excluded_count":len(rejected),
            "excluded_rows":rejected[:100],"results":[{"group":g,"value":fmt(Decimal(v)/n if operation=="mean" else Decimal(v)),"count":n,"rows":rr} for g,v,n,rr in results]}
