"""Deterministic replay of Smallville retrieval, reflection counters, and grid paths."""
from collections import deque

from agent_primitives import memory_retrieval
from mathematical_evaluation import number


def smallville_memory_tick(request):
    """Update access time after each supplied focus and account for stored events."""
    profile = request["profile"]
    decay = number(profile["recency_decay"])
    weights = [number(profile[field]) for field in ("recency_w", "importance_w", "relevance_w")]
    maximum = number(profile["importance_trigger_max"])
    remaining = number(profile["importance_trigger_curr"])
    count = profile["importance_ele_n"]
    if maximum <= 0 or remaining > maximum or type(count) is not int or count < 0:
        raise ValueError("Invalid Smallville reflection counters")
    memories = request["memories"]
    if not isinstance(memories, list) or len(memories) > 1000:
        raise ValueError("Provide up to 1000 event or thought memories")
    rows = {}
    for memory in memories:
        key = memory["id"]
        if not isinstance(key, str) or not key or key in rows or memory["kind"] not in ("EVENT", "THOUGHT"):
            raise ValueError("Unique memory IDs and event or thought kinds are required")
        rows[key] = dict(memory)
    ordered = sorted(rows.values(), key=lambda row: row["kind"] == "THOUGHT")
    stored = request.get("stored_event_ids", [])
    if (not isinstance(stored, list) or any(not isinstance(key, str) for key in stored)
            or len(set(stored)) != len(stored)):
        raise ValueError("Use unique newly stored event IDs")
    for key in stored:
        event = rows.get(key, {})
        if event.get("kind") != "EVENT" or event.get("permitted") is not True:
            raise ValueError("Newly stored events must be permitted event memories")
        importance = number(event["importance"])
        if not 1 <= importance <= 10:
            raise ValueError("Event importance must be on the Smallville 1 to 10 scale")
        remaining -= importance
    count += len(stored)

    focuses = request["focuses"]
    if not isinstance(focuses, list) or not 1 <= len(focuses) <= 32:
        raise ValueError("Provide 1 to 32 ordered unique focuses")
    now = number(request["now_hour"])
    eligible = {row["id"] for row in ordered if row.get("permitted") is True
                and "idle" not in row["embedding_key"]}
    hits = []
    seen = set()
    for focus in focuses:
        key, relevance = focus["id"], focus["relevance"]
        if (not isinstance(key, str) or not key or key in seen or not isinstance(relevance, dict)
                or set(relevance) != eligible):
            raise ValueError("Use unique focus IDs and one relevance value per eligible memory")
        seen.add(key)
        packet = {"convention": "SMALLVILLE_REFERENCE_RANK", "now_hour": now,
                  "k": request["k"], "decay": decay, "weights": weights,
                  "memories": [dict(row, relevance=relevance.get(row["id"])) for row in ordered]}
        selected = memory_retrieval(packet)["selected"]
        for row in selected:
            rows[row["id"]]["last_access_hour"] = now
        hits.append({"focus_id": key, "selected": selected})

    due = remaining <= 0 and any(row.get("permitted") is True for row in ordered)
    completed = request.get("reflection_completion_attested", False)
    if type(completed) is not bool or (completed and not due):
        raise ValueError("Only a due reflection may have an attested completion")
    return {"method": "SMALLVILLE_RELEASED_STATE_REPLAY", "focus_results": hits,
            "last_access_hours": {row["id"]: row["last_access_hour"] for row in ordered
                                  if row.get("permitted") is True},
            "reflection_due_before_completion": due, "reflection_completion_attested": completed,
            "importance_trigger_before_completion": remaining,
            "importance_trigger_curr": maximum if completed else remaining,
            "importance_ele_n": 0 if completed else count,
            "recency_decay": decay, "weights_recency_importance_relevance": weights,
            "importance_trigger_max": maximum,
            "note": "The input supplies permitted memory, relevance, and any reflection completion. The replay updates only deterministic state."}


def smallville_grid_path(request):
    """Shortest four-neighbor path with released predecessor order and explicit failure."""
    grid = request["grid"]
    if (not isinstance(grid, list) or not grid or not isinstance(grid[0], str) or not grid[0]
            or any(not isinstance(row, str) or len(row) != len(grid[0]) for row in grid)
            or len(grid) * len(grid[0]) > 50_000):
        raise ValueError("Use a rectangular grid of up to 50,000 characters")
    height, width = len(grid), len(grid[0])
    collision = request["collision"]
    if not isinstance(collision, str) or len(collision) != 1:
        raise ValueError("Declare the grid collision character")

    def point(value):
        if (not isinstance(value, list) or len(value) != 2 or any(type(v) is not int for v in value)
                or not (0 <= value[0] < width and 0 <= value[1] < height)
                or grid[value[1]][value[0]] == collision):
            raise ValueError("Start and end must be passable in-bounds [x, y] coordinates")
        return tuple(value)

    def neighbors(x, y):
        for a, b in ((x, y - 1), (x - 1, y), (x, y + 1), (x + 1, y)):
            if 0 <= a < width and 0 <= b < height and grid[b][a] != collision:
                yield a, b

    start, end = point(request["start"]), point(request["end"])
    distance = {start: 0}
    pending = deque([start])
    while pending and end not in distance:
        current = pending.popleft()
        for other in neighbors(*current):
            if other not in distance:
                distance[other] = distance[current] + 1
                pending.append(other)
    result = {"method": "SMALLVILLE_WAVEFRONT_PREDECESSOR_ORDER", "distance": distance.get(end)}
    if end not in distance:
        return {**result, "status": "UNREACHABLE", "path": None}
    if distance[end] > 151:
        return {**result, "status": "AUTHOR_WAVE_CAP_EXCEEDED", "path": None}
    path = [end]
    while path[-1] != start:
        current = path[-1]
        path.append(next(other for other in neighbors(*current)
                         if distance.get(other) == distance[current] - 1))
    return {**result, "status": "FOUND", "path": [list(x) for x in reversed(path)]}
