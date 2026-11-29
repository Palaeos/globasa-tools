# jpn→qgb: Japanese has no letter case to copy, so capitalise each sentence start.
# A sed script file, because the apertium wrapper mangles backslash escapes in modes.xml.
# Line breaks are still superblanks ([\n]) here, so brackets may stand between.
# A line can open with superblanks: the apertium wrapper puts [<STREAMCMD:SETVAR:...>] first
# whenever AP_SETVAR is set (story mode), which used to leave the first word in lower case.
s/(^(\[[^]]*\]|[][])*|[.?!][] []+)([a-z])/\1\U\3/g
