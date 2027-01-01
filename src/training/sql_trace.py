"""Short outline of a training gold query (M32 `trace` screen): tables, joins, columns with their table.

Training rows only: at inference the model writes the outline itself. Nothing is guessed. A query gets no outline when it
cannot be read, when a name cannot be tied to one database column, or when a join has no key (column = column).
"""
import sqlite3


class Unparsable(ValueError):
    """sqlglot or SQLite cannot read the query."""


class Unresolved(ValueError):
    """A column or a join of the query cannot be tied to database columns."""


def columns_read(connection, sql):
    """{(table, column)}, lower case, that SQLite itself reads for the query. Needs a connection of rich_schema.connect."""
    read = set()

    def watch(action, table, column, *_):
        if action == sqlite3.SQLITE_READ and table and column:
            read.add((table.lower(), column.lower()))
        return sqlite3.SQLITE_OK
    connection.set_authorizer(watch)
    try:
        connection.execute('EXPLAIN ' + sql.strip())
    except (sqlite3.Error, sqlite3.Warning) as exc:
        raise Unparsable(str(exc)) from None
    finally:
        connection.set_authorizer(None)
    return read


def position(column):
    """Where a column starts in the query: its first part, as sqlglot gives no position to a quoted name after a dot (T1.'name')."""
    return column.parts[0].meta['start']


class Query:
    """A parsed query and the FROM items of each of its SELECTs."""

    def __init__(self, sql, schema):
        import sqlglot
        from sqlglot import exp
        from sqlglot.optimizer.scope import traverse_scope
        self.exp, self.sql = exp, sql
        self.tables = {t['table'].lower(): (t['table'], {c.lower(): c for c, _, _ in t['columns']}) for t in schema}
        try:
            self.scopes = traverse_scope(sqlglot.parse_one(sql, read='sqlite'))
            self.sources = {id(scope): {name.lower(): source for name, (_, source) in scope.selected_sources.items()}
                            for scope in self.scopes}
        except (sqlglot.errors.SqlglotError, RecursionError) as exc:
            raise Unparsable(str(exc)) from None
        if not {s.name.lower() for named in self.sources.values() for s in named.values() if isinstance(s, exp.Table)} <= set(self.tables):
            raise Unresolved('a table outside the schema')

    def find(self, source, name):
        """Column `name` of a FROM item: (table, column), None when it is computed there; KeyError when it is absent."""
        if isinstance(source, self.exp.Table):
            table, columns = self.tables[source.name.lower()]
            return table, columns[name]
        query = source.expression
        for item in query.selects:
            if item.is_star and isinstance(query, self.exp.Select):
                for inner in self.sources[id(source)].values():
                    try:
                        return self.find(inner, name)
                    except KeyError:
                        pass
            elif item.alias_or_name.lower() == name:
                column = item.unalias()
                plain = isinstance(query, self.exp.Select) and isinstance(column, self.exp.Column)
                return self.resolve(column, source)[1] if plain else None  # A set operation mixes several columns.
        raise KeyError(name)

    def resolve(self, column, scope):
        """(FROM item, (table, column)); the second is None for a computed column, both for an alias or a string."""
        name, qualifier, exp = column.name.lower(), column.table.lower(), self.exp
        united = not isinstance(scope.expression, exp.Select)  # ORDER BY of a set operation names an output column.
        outputs = {(item.alias_or_name if united else item.alias).lower() for item in scope.expression.selects} - {''}
        if not qualifier and name in outputs and isinstance(column.parent, exp.Ordered):
            return None, None  # SQLite looks at the aliases first in ORDER BY, elsewhere at the columns.
        current = scope
        while current is not None:
            found = []
            for alias, source in self.sources[id(current)].items():
                if qualifier in ('', alias):
                    try:
                        found.append(((id(current), alias), self.find(source, name)))
                    except KeyError:
                        pass
            if len(found) == 1:
                return found[0]
            if found:
                raise Unresolved(f'{name} is in several tables')
            current = current.parent
        # SQLite takes a double-quoted name that is no column for a string.
        if not qualifier and (name in outputs or self.sql[position(column)] == '"'):
            return None, None
        raise Unresolved(f'{column.sql()} is no column')

    def keys(self, scope):
        """[(position, column, column)] of one SELECT: its equalities between columns of two FROM items."""
        exp, sources = self.exp, self.sources[id(scope)]
        if len(sources) < 2:
            return []
        select, out, groups = scope.expression, [], {alias: {alias} for alias in sources}
        joins = select.args.get('joins') or []
        if any(join.args.get('using') or join.args.get('method') for join in joins):
            raise Unresolved('USING or NATURAL join')
        conditions = [join.args.get('on') for join in joins] + [select.args['where'].this if select.args.get('where') else None]
        for condition in conditions:
            for part in condition.flatten() if isinstance(condition, exp.And) else [condition]:
                part = part.unnest() if part is not None else None
                if not isinstance(part, exp.EQ):
                    continue
                sides = part.left.unnest(), part.right.unnest()
                if not all(isinstance(side, exp.Column) for side in sides):
                    continue
                (left, a), (right, b) = (self.resolve(side, scope) for side in sides)
                if a and b and left != right and left[0] == right[0] == id(scope):
                    out.append((position(sides[0]), a, b))
                    merged = groups[left[1]] | groups[right[1]]
                    groups.update(dict.fromkeys(merged, merged))
        if len(groups[next(iter(groups))]) < len(sources):
            raise Unresolved('a join without column = column')
        return out


def trace(sql, schema, connection):
    """The three lines of the outline. schema: rich_schema.read_schema(connection)."""
    read, query = columns_read(connection, sql), Query(sql, schema)
    exp, tables, joins, columns = query.exp, [], [], []
    for scope in query.scopes:
        joins += query.keys(scope)
        for source in query.sources[id(scope)].values():
            if isinstance(source, exp.Table):
                tables.append((source.this.meta['start'], query.tables[source.name.lower()][0]))
        for column in scope.find_all(exp.Column):
            if not column.is_star:
                origin = query.resolve(column, scope)[1]
                if origin:
                    columns.append((position(column), '.'.join(origin)))
    # The database's own reading decides: a wrong or missing table of a column, or SELECT * on a table, shows here.
    if {name.lower() for _, name in columns} != {'.'.join(pair) for pair in read}:
        raise Unresolved('the columns differ from those SQLite reads')

    def line(items):
        return ', '.join(dict.fromkeys(text for _, text in sorted(items)))
    keys = [(position, f"{'.'.join(a)} = {'.'.join(b)}") for position, a, b in joins]
    return f'tables: {line(tables)}\njoins: {line(keys) or "none"}\ncolumns: {line(columns)}'
