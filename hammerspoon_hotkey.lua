-- Add this to ~/.hammerspoon/init.lua
-- Global toggle on Shift+Space.

local script = "/Users/luisrosal/opencode-voice-flow/transcribe_toggle_clipboard.py"
local debugLog = "/tmp/opencode-voice-hs.log"

local function logDebug(msg)
  local ts = os.date("%Y-%m-%d %H:%M:%S")
  local line = string.format("[%s] %s\n", ts, msg)
  local f = io.open(debugLog, "a")
  if f then
    f:write(line)
    f:close()
  end
  print(line)
end

local function notifyAndAlert(message)
  hs.notify.new({ title = "Voice STT", informativeText = message }):send()
  hs.alert.show(message, 1)
  logDebug("notify: " .. message)
end

local function handleOutput(out)
  if not out or out == "" then
    return
  end
  logDebug("task output: " .. out:gsub("\n", "\\n"))

  if string.find(out, "EVENT:START", 1, true) then
    notifyAndAlert("Recording started")
  end
  if string.find(out, "EVENT:STOP", 1, true) then
    notifyAndAlert("Recording stopped")
  end
  if string.find(out, "EVENT:DONE", 1, true) then
    notifyAndAlert("Transcription done and copied")
  end
  if string.find(out, "EVENT:ERROR", 1, true) then
    notifyAndAlert("Transcription failed or empty")
  end
end

local function runToggle()
  hs.alert.show("Voice toggle")
  logDebug("hotkey pressed, launching task")
  local task = hs.task.new("/usr/bin/python3", function(exitCode, stdout, stderr)
    logDebug("task finished, exitCode=" .. tostring(exitCode))
    handleOutput((stdout or "") .. "\n" .. (stderr or ""))
  end, function(chunk)
    handleOutput(chunk)
    return true
  end, { "-u", script })

  if not task then
    notifyAndAlert("Failed to create task")
    logDebug("task creation failed")
    return
  end

  local ok = task:start()
  logDebug("task:start() => " .. tostring(ok))
  if not ok then
    notifyAndAlert("Failed to start task")
  end
end

hs.hotkey.bind({"shift"}, "space", runToggle)
hs.alert.show("Voice hotkey loaded: Shift+Space")
