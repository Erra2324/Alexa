from scp_assistant.homeassistant.resolver import resolve_target

AREAS = ["Kitchen", "Living Room", "Hallway", "Bedroom"]


def ids(resolution):
    return sorted(e.entity_id for e in resolution.entities)


def test_exact_entity_id(entities):
    assert ids(resolve_target("light.hallway", entities, AREAS)) == ["light.hallway"]


def test_area_resolves_to_all_devices_in_zone(entities):
    r = resolve_target("kitchen lights", entities, AREAS)
    assert r.matched_by == "area"
    assert ids(r) == ["light.kitchen_ceiling", "light.kitchen_counter"]
    assert ids(resolve_target("the kitchen zone", entities, AREAS)) == ids(r)


def test_area_plus_qualifier(entities):
    assert ids(resolve_target("kitchen ceiling light", entities, AREAS)) == ["light.kitchen_ceiling"]


def test_friendly_name_and_fuzzy(entities):
    assert ids(resolve_target("Reading Lamp", entities, AREAS)) == ["light.living_room_lamp"]
    assert ids(resolve_target("reading lamp in the living room", entities, AREAS)) == ["light.living_room_lamp"]
    assert ids(resolve_target("hallway light", entities, AREAS)) == ["light.hallway"]


def test_all(entities):
    assert len(resolve_target("all lights", entities, AREAS).entities) == len(entities)


def test_list_of_targets(entities):
    assert ids(resolve_target("hallway and bedroom", entities, AREAS)) == ["light.bedroom_ceiling", "light.hallway"]


def test_ambiguous_target_is_reported(entities):
    r = resolve_target("ceiling", entities, AREAS)
    assert r.ambiguous
    assert {e.entity_id for e in r.candidates} == {"light.kitchen_ceiling", "light.bedroom_ceiling"}


def test_no_match(entities):
    r = resolve_target("garage door", entities, AREAS)
    assert not r.ok and not r.ambiguous
