extends Node

## Drop-in Godot 4.5 NobodyWho dialogue controller for Lore-Locked NPCs.

@export var nobody_who_chat: Node
@export var gbnf_path: String = "res://integrations/npc_dialogue.gbnf"

func _ready() -> void:
	if nobody_who_chat and FileAccess.file_exists(gbnf_path):
		var grammar := FileAccess.get_file_as_string(gbnf_path)
		if nobody_who_chat.has_method("set_grammar"):
			nobody_who_chat.set_grammar(grammar)

func ask_npc(world_state: Dictionary, player_line: String) -> void:
	var prompt := "[WORLD_STATE]: %s\nPlayer: %s" % [JSON.stringify(world_state), player_line]
	nobody_who_chat.say(prompt)

func parse_npc_json(raw_text: String) -> Dictionary:
	var parsed = JSON.parse_string(raw_text)
	if typeof(parsed) == TYPE_DICTIONARY and parsed.has("dialogue") and parsed.has("action_trigger"):
		return parsed
	return {
		"lore_check": "fallback_parse_error",
		"emotion": "guarded",
		"dialogue": "Keep your voice down, traveler.",
		"action_trigger": "none",
	}
