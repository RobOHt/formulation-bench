"""Generates Python for the published UncountablePythonSDK.

Twin of src/engine/sdkCodegen.ts. test_sdk_contract.py runs this output against the
real package, and shared/sdk_contract.json holds both files to the same text.
"""

import json
import re
from typing import Any, Dict, List

SDK_VERSION = "0.0.221"

# Experiments are `recipe` entities in the SDK. Suppliers have no built-in entity type.
ENTITY_TYPES = {
    "experiment": "RECIPE",
    "calculation": "RECIPE",
    "output": "RECIPE",
    "recipe": "RECIPE_INGREDIENT",
    "ingredient": "INGREDIENT",
    "lot": "INGREDIENT_LOT",
    "ingredient_lot": "INGREDIENT_LOT",
    "supplier": "CUSTOM_ENTITY",
}

CLIENT_LINES = [
    "client = Client(",
    '    base_url=os.environ["UNC_BASE_URL"],',
    "    auth_details=AuthDetailsApiKey(",
    '        api_id=os.environ["UNC_API_ID"],',
    '        api_secret_key=os.environ["UNC_API_SECRET_KEY"],',
    "    ),",
    ")",
]


def is_datetime_filter(spec: Dict[str, Any]) -> bool:
    column = spec["column"]
    return spec["operator"] == "datetime_range" or (
        column["kind"] == "direct" and column["refName"] == "created_at"
    )


def _quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _entity_expr(entity_type: str) -> str:
    name = ENTITY_TYPES.get(entity_type, "CUSTOM_ENTITY")
    return "RECIPE" if name == "RECIPE" else f"entity_t.EntityType.{name}"


def _base_entity_expr(col: Dict[str, Any]) -> str:
    if col["kind"] == "direct":
        return _entity_expr(col["entityType"])
    return _base_entity_expr(col["via"] if col["kind"] == "transitive" else col["source"])


def _leaf_ref_name(col: Dict[str, Any]) -> str:
    if col["kind"] == "direct":
        return col["refName"]
    return _leaf_ref_name(col["target"] if col["kind"] == "transitive" else col["source"])


def _hang(text: str, spaces: int) -> str:
    """Indents every line after the first."""
    return ("\n" + " " * spaces).join(text.split("\n"))


def _identifier_expr(col: Dict[str, Any]) -> str:
    if col["kind"] == "direct":
        return f"field({_entity_expr(col['entityType'])}, {_quote(col['refName'])})"
    if col["kind"] == "transitive":
        return "\n".join(
            [
                "listing_t.ColumnIdentifierTransitive(",
                f"    entity_type={_base_entity_expr(col['target'])},",
                f"    via={_hang(_identifier_expr(col['via']), 4)},",
                f"    target={_hang(_identifier_expr(col['target']), 4)},",
                ")",
            ]
        )
    return "\n".join(
        [
            "listing_t.ColumnIdentifierIdResolving(",
            f"    source={_hang(_identifier_expr(col['source']), 4)},",
            "    resolve=listing_t.LoadResolveType.LABEL,",
            ")",
        ]
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(value)


def _datetime_text(day: str, end_of_day: bool) -> str:
    year, month, date = (int(part) for part in day.split("-"))
    return f"datetime({year}, {month}, {date}, {'23, 59, 59, ' if end_of_day else ''}tzinfo=UTC)"


def _tuple_text(values: List[str]) -> str:
    quoted = [_quote(v) for v in values]
    if len(quoted) == 1:
        return f"({quoted[0]},)"
    if len(quoted) <= 4:
        return f"({', '.join(quoted)})"
    rows = [f"    {', '.join(quoted[i : i + 5])}," for i in range(0, len(quoted), 5)]
    return "\n".join(["(", *rows, ")"])


def _condition_text(prop: str, spec: Dict[str, Any]) -> str:
    column = f"Experiment.{prop}"
    operator = spec["operator"]
    raw = spec["value"]
    if is_datetime_filter(spec):
        if isinstance(raw, list):
            bounds = [
                f"start={_datetime_text(raw[0], False)}",
                f"end={_datetime_text(raw[1], True)}",
            ]
        elif operator in ("lte", "lt"):
            bounds = [f"end={_datetime_text(str(raw), True)}"]
        else:
            bounds = [f"start={_datetime_text(str(raw), False)}"]
        return "\n".join(
            [
                f"{column}.datetime_range(",
                "    value=listing_t.DatetimeRange(",
                *[f"        {b}," for b in bounds],
                "    )",
                ")",
            ]
        )
    if operator == "includes":
        return f"{column}.includes({_tuple_text(raw if isinstance(raw, list) else [str(raw)])})"
    if not _is_number(raw):
        return f"{column} == {_quote(raw)}"

    value = f'Decimal("{_number_text(raw)}")'
    if operator == "lt":
        # NumericColumn has no `<`, so this one goes through filter_specs().
        return f"listing_t.FilterSpecLess(column={column}.identifier, value={value})"
    symbol = {"eq": "==", "gte": ">=", "lte": "<=", "gt": ">"}[operator]
    return f"{column} {symbol} {value}"


def _fetch_line(budget: Dict[str, Any]) -> str:
    if budget["fetchPageAllowed"]:
        return "rows = query.fetch_page(limit=100)"
    if not budget["allAllowed"]:
        if budget["filterWidth"] > budget["maxFilterWidth"]:
            return f"# Not sent. These filters are {budget['filterWidth']} wide and the API allows {budget['maxFilterWidth']}."
        return "# Not sent. all() raises ValueError for these filters, so filter on fewer values."
    count = budget["splitRequestCount"]
    return f"rows = query.all()  # {'1 request' if count == 1 else f'{count} requests'}"


def build_sdk_query_code(filters: List[Dict[str, Any]], budget: Dict[str, Any]) -> str:
    prop_by_column: Dict[str, str] = {}
    declarations: List[str] = []
    column_classes = {"PrimaryKeyColumn"}
    conditions: List[str] = []
    specs: List[str] = []

    for spec in filters:
        key = json.dumps(spec["column"], sort_keys=True)
        prop = prop_by_column.get(key)
        if prop is None:
            leaf = re.sub(r"[^A-Za-z0-9_]", "_", _leaf_ref_name(spec["column"]))
            base = "record_id" if leaf == "id" else leaf
            taken = set(prop_by_column.values())
            prop = base
            n = 2
            while prop in taken:
                prop = f"{base}_{n}"
                n += 1
            prop_by_column[key] = prop

            if is_datetime_filter(spec):
                column_class = "DatetimeColumn"
            elif _is_number(spec["value"]):
                column_class = "NumericColumn"
            else:
                column_class = "TextColumn"
            column_classes.update({column_class, "NullableColumn"})
            identifier = _identifier_expr(spec["column"])
            declarations.append(
                f"    {prop} = {column_class}(\n        {_hang(identifier, 8)},\n        NullableColumn,\n    )"
                if "\n" in identifier
                else f"    {prop} = {column_class}({identifier}, NullableColumn)"
            )
        text = _condition_text(prop, spec)
        (specs if text.startswith("listing_t.FilterSpecLess") else conditions).append(text)

    uses_decimal = any("Decimal(" in c for c in [*conditions, *specs])

    def block(method: str, items: List[str]) -> List[str]:
        return [f"    .{method}(", *[f"        {_hang(item, 8)}," for item in items], "    )"]

    return "\n".join(
        [
            "import os",
            *(["from datetime import UTC, datetime"] if "DatetimeColumn" in column_classes else []),
            *(["from decimal import Decimal"] if uses_decimal else []),
            "",
            "from uncountable.core import AuthDetailsApiKey, Client",
            "from uncountable.core.query.builder import QueryBuilder",
            "from uncountable.core.query.column import (",
            *[f"    {name}," for name in sorted(column_classes)],
            ")",
            "from uncountable.core.query.row import QueryRow",
            f"from uncountable.types import entity_t{', listing_t' if declarations else ''}",
            "",
            "RECIPE = entity_t.EntityType.RECIPE",
            "",
            "",
            *(
                [
                    "def field(entity_type: entity_t.EntityType, ref_name: str):",
                    "    return listing_t.ColumnIdentifierEntityRefName(",
                    "        entity_type=entity_type, ref_name=ref_name",
                    "    )",
                    "",
                    "",
                    "# These ref names come from the demo's sample data, so swap in your own.",
                ]
                if declarations
                else []
            ),
            "class Experiment(QueryRow):",
            "    id = PrimaryKeyColumn(RECIPE)",
            *declarations,
            "",
            "",
            *CLIENT_LINES,
            "query = (",
            "    QueryBuilder(client=client, model=Experiment)",
            *(block("filter", conditions) if conditions else []),
            *(block("filter_specs", specs) if specs else []),
            ")",
            _fetch_line(budget),
        ]
    )


def build_sdk_upload_code(project_slug: str) -> str:
    return "\n".join(
        [
            "import os",
            "from pathlib import Path",
            "",
            "from uncountable.core import AuthDetailsApiKey, Client, MediaFileUpload",
            "from uncountable.types import generic_upload_t",
            "from uncountable.types.identifier_t import IdentifierKeyId",
            "",
            *CLIENT_LINES,
            "",
            "# MediaFileUpload opens the path exactly as given, so expand ~ before passing it in.",
            f'export_path = Path("~/lab_exports/{project_slug}_export.csv").expanduser()',
            "uploaded_file = client.upload_files(",
            "    file_uploads=[MediaFileUpload(path=str(export_path))]",
            ")[0]",
            "",
            "# Swap in the uploader and material family ids from your own platform.",
            "client.invoke_uploader(",
            "    file_ids=[uploaded_file.file_id],",
            "    uploader_key=IdentifierKeyId(id=1),",
            "    destination=generic_upload_t.UploadDestinationMaterialFamily(",
            "        material_family_key=IdentifierKeyId(id=1)",
            "    ),",
            ")",
        ]
    )
