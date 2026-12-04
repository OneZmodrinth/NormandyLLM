//! Chat formatting for Qwen3.5 (its Jinja chat template, re-implemented) and parsing of the model output into
//! OpenAI-style reasoning_content / content / tool_calls.

use crate::json::{obj, Json};

/// which chat template / tool-call syntax the model speaks
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family {
    Qwen35,
    /// DeepSeek-V4.1: <｜User｜>/<｜Assistant｜>, <think>, DSML tool calls
    DeepSeek41,
    /// Qwen4: "Reasoning effort is set to xhigh|high|low|off." system line, <think>..</think>, XML tool calls,
    /// tool results as their own `tool` role
    Qwen4,
}

pub struct ChatOpts {
    pub enable_thinking: bool,
    pub reasoning_effort: String, // xhigh (default), medium, low (DeepSeek: "max" adds the max-effort preamble)
    pub preserve_thinking: Option<bool>,
    pub add_generation_prompt: bool,
    pub family: Family,
}

impl Default for ChatOpts {
    fn default() -> Self {
        ChatOpts { enable_thinking: true, reasoning_effort: "xhigh".into(), preserve_thinking: None, add_generation_prompt: true,
                   family: Family::Qwen35 }
    }
}

impl Family {
    /// the text that starts the tool-call section of an answer
    pub fn tool_marker(self) -> &'static str {
        match self {
            Family::Qwen35 | Family::Qwen4 => "<tool_call>",
            Family::DeepSeek41 => "<｜DSML｜tool_calls>",
        }
    }
}

const DSML: &str = "｜DSML｜";

/// DeepSeek-V4.1 chat template (tokenizer.chat_template of the GGUF, re-implemented)
fn render_ds41(messages: &[Json], tools: Option<&[Json]>, o: &ChatOpts) -> Result<(String, Vec<String>), String> {
    let mut images = Vec::new();
    let thinking = o.enable_thinking;
    let drop_thinking = !o.preserve_thinking.unwrap_or(false);
    let mut sys = String::new();
    let mut first = true;
    for m in messages {
        if m.get("role").and_then(|r| r.str()) == Some("system") {
            let c = content_text(m.get("content"), &mut images);
            if !first {
                sys.push_str("\n\n");
            }
            sys.push_str(&c);
            first = false;
        }
    }
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
    if has_tools {
        let mut schemas = String::new();
        for t in tools.unwrap() {
            if t.get("type").and_then(|x| x.str()) == Some("function") {
                if let Some(f) = t.get("function") {
                    schemas.push_str(&f.dump());
                    schemas.push('\n');
                }
            }
        }
        let header = format!(concat!(
            "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{d}tool_calls>\" block like the following:\n\n",
            "<{d}tool_calls>\n<{d}invoke name=\"$TOOL_NAME\">\n<{d}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{d}parameter>\n...\n</{d}invoke>\n",
            "<{d}invoke name=\"$TOOL_NAME2\">\n...\n</{d}invoke>\n</{d}tool_calls>\n\n",
            "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n",
            "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n",
            "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n"), d = DSML);
        let footer = "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
        sys = if sys.is_empty() { format!("{header}{schemas}{footer}") } else { format!("{sys}\n\n{header}{schemas}{footer}") };
    }
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    if thinking && o.reasoning_effort == "max" && !messages.is_empty() {
        out.push_str("Reasoning Effort: Absolute maximum with no shortcuts permitted.\nYou MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\nExplicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n");
    }
    out.push_str(&sys);
    let role = |m: &Json| m.get("role").and_then(|r| r.str()).unwrap_or("").to_string();
    let last_user = messages.iter().rposition(|m| matches!(role(m).as_str(), "user" | "developer" | "tool"));
    let has_tool_msgs = messages.iter().any(|m| role(m) == "tool");
    let mut in_user = false;
    for (i, m) in messages.iter().enumerate() {
        match role(m).as_str() {
            "user" | "developer" | "tool" => {
                if in_user {
                    out.push_str("\n\n");
                } else {
                    out.push_str("<｜User｜>");
                    in_user = true;
                }
                let c = content_text(m.get("content"), &mut images);
                if role(m) == "tool" {
                    out.push_str(&format!("<tool_result>{c}</tool_result>"));
                } else {
                    out.push_str(&c);
                }
            }
            "assistant" => {
                in_user = false;
                out.push_str("<｜Assistant｜>");
                let after_last = last_user.map(|l| i > l).unwrap_or(true);
                let keep = thinking && (!drop_thinking || has_tools || after_last || has_tool_msgs);
                if keep {
                    out.push_str("<think>");
                    if let Some(r) = m.get("reasoning_content").and_then(|r| r.str()) {
                        out.push_str(r);
                    }
                    out.push_str("</think>");
                } else {
                    out.push_str("</think>");
                }
                let c = content_text(m.get("content"), &mut images);
                out.push_str(&c);
                if let Some(Json::Arr(tcs)) = m.get("tool_calls") {
                    if !tcs.is_empty() {
                        out.push_str(&format!("\n\n<{DSML}tool_calls>\n"));
                        for tc in tcs {
                            let f = tc.get("function").unwrap_or(tc);
                            let name = f.get("name").and_then(|n| n.str()).unwrap_or("");
                            out.push_str(&format!("<{DSML}invoke name=\"{name}\">\n"));
                            let args = match f.get("arguments") {
                                Some(Json::Str(s)) => Json::parse(s).unwrap_or(Json::Obj(vec![])),
                                Some(j) => j.clone(),
                                None => Json::Obj(vec![]),
                            };
                            let mut any = false;
                            if let Json::Obj(kv) = &args {
                                for (k, v) in kv {
                                    any = true;
                                    match v {
                                        Json::Str(sv) => out.push_str(&format!("<{DSML}parameter name=\"{k}\" string=\"true\">{sv}</{DSML}parameter>\n")),
                                        _ => out.push_str(&format!("<{DSML}parameter name=\"{k}\" string=\"false\">{}</{DSML}parameter>\n", v.dump())),
                                    }
                                }
                            }
                            if !any {
                                out.push('\n');
                            }
                            out.push_str(&format!("</{DSML}invoke>\n"));
                        }
                        out.push_str(&format!("</{DSML}tool_calls>"));
                    }
                }
                out.push_str("<｜end▁of▁sentence｜>");
            }
            _ => {}
        }
    }
    if o.add_generation_prompt {
        out.push_str("<｜Assistant｜>");
        out.push_str(if thinking { "<think>" } else { "</think>" });
    }
    Ok((out, images))
}

/// `<｜DSML｜invoke name="F">` + `<｜DSML｜parameter name="P" string="true|false">V</｜DSML｜parameter>`
fn parse_dsml(text: &str) -> Vec<ToolCall> {
    let mut out = vec![];
    let inv = format!("<{DSML}invoke name=\"");
    let inv_end = format!("</{DSML}invoke>");
    let par = format!("<{DSML}parameter name=\"");
    let par_end = format!("</{DSML}parameter>");
    let mut rest = text;
    while let Some(a) = rest.find(&inv) {
        let after = &rest[a + inv.len()..];
        let ne = after.find('"').unwrap_or(after.len());
        let name = after[..ne].to_string();
        let body_end = after.find(&inv_end).unwrap_or(after.len());
        let mut body = &after[(ne + 1).min(body_end)..body_end];
        let mut args: Vec<(String, Json)> = vec![];
        while let Some(p) = body.find(&par) {
            let pa = &body[p + par.len()..];
            let pe = pa.find('"').unwrap_or(pa.len());
            let pname = pa[..pe].to_string();
            let tag_end = pa.find('>').unwrap_or(pa.len());
            let is_str = !pa[..tag_end].contains("string=\"false\"");
            let vs = (tag_end + 1).min(pa.len());
            let ve = pa[vs..].find(&par_end).map(|x| vs + x).unwrap_or(pa.len());
            let val = &pa[vs..ve];
            let v = if is_str { Json::Str(val.to_string()) } else { Json::parse(val.trim()).unwrap_or_else(|_| Json::Str(val.to_string())) };
            args.push((pname, v));
            body = &pa[(ve + par_end.len()).min(pa.len())..];
        }
        out.push(ToolCall { name, arguments: Json::Obj(args).dump() });
        rest = &after[(body_end + inv_end.len()).min(after.len())..];
    }
    out
}

/// number of images in a message content (vision)
pub fn content_text(c: Option<&Json>, images: &mut Vec<String>) -> String {
    match c {
        None | Some(Json::Null) => String::new(),
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Arr(items)) => {
            let mut o = String::new();
            for it in items {
                let ty = it.get("type").and_then(|t| t.str()).unwrap_or("");
                if ty == "image_url" || ty == "image" || it.get("image_url").is_some() || it.get("image").is_some() {
                    let url = it.path(&["image_url", "url"]).or_else(|| it.get("image_url")).or_else(|| it.get("image"))
                        .and_then(|u| u.str()).unwrap_or("").to_string();
                    images.push(url);
                    o.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                } else if let Some(t) = it.get("text").and_then(|t| t.str()) {
                    o.push_str(t);
                }
            }
            o
        }
        Some(other) => other.dump(),
    }
}

fn trim(s: &str) -> &str {
    s.trim()
}

/// Qwen4 effort from the request: thinking off -> "off"; OpenAI names map onto Qwen4's four levels
pub fn qwen4_effort(o: &ChatOpts) -> Result<&'static str, String> {
    if !o.enable_thinking {
        return Ok("off");
    }
    Ok(match o.reasoning_effort.as_str() {
        "xhigh" | "max" => "xhigh",
        "" | "high" | "medium" => "high",
        "low" | "minimal" => "low",
        "off" | "none" => "off",
        e => return Err(format!("Unexpected reasoning effort {e}. Supported efforts are xhigh, high, low and off.")),
    })
}

/// Qwen4's chat template (tokenizer.chat_template of the GGUF) re-implemented
fn render_qwen4(messages: &[Json], tools: Option<&[Json]>, o: &ChatOpts) -> Result<(String, Vec<String>), String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let effort = qwen4_effort(o)?;
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            let spec = if t.get("type").and_then(|x| x.str()) == Some("function") && t.get("function").is_some() {
                t.clone()
            } else if let Some(f) = t.get("function") {
                obj(vec![("type", Json::Str("function".into())), ("function", f.clone())])
            } else {
                obj(vec![("type", Json::Str("function".into())), ("function", t.clone())])
            };
            out.push_str(&spec.dump_spaced());
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");
    let role = |m: &Json| m.get("role").and_then(|r| r.str()).unwrap_or("").to_string();
    let preserve = o.preserve_thinking.unwrap_or(true);
    let last_user = messages.iter().rposition(|m| role(m) == "user");
    let mut images = vec![];
    for (i, m) in messages.iter().enumerate() {
        let r = role(m);
        let r = if r == "developer" { "system".to_string() } else { r };
        match r.as_str() {
            "system" | "user" => {
                let c = content_text(m.get("content"), &mut images);
                out.push_str(&format!("<|im_start|>{r}\n{c}<|im_end|>\n"));
            }
            "assistant" => {
                let reasoning = if !preserve && last_user.map(|u| i < u).unwrap_or(false) {
                    String::new()
                } else {
                    m.get("reasoning_content").or_else(|| m.get("reasoning")).map(|x| {
                        let mut im = vec![];
                        content_text(Some(x), &mut im)
                    }).unwrap_or_default().trim().to_string()
                };
                let c = content_text(m.get("content"), &mut images).trim().to_string();
                out.push_str("<|im_start|>assistant\n<think>");
                if effort == "off" && reasoning.is_empty() {
                    out.push_str("</think>");
                } else {
                    out.push_str(&reasoning);
                    out.push_str("</think>");
                }
                out.push_str(&c);
                if let Some(calls) = m.get("tool_calls").and_then(|t| t.arr()) {
                    for tc in calls {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|n| n.str()).unwrap_or("");
                        out.push_str(&format!("<tool_call>\n<function={name}>\n"));
                        let args = match f.get("arguments") {
                            Some(Json::Str(s)) if !s.trim().is_empty() => Json::parse(s).map_err(|_| "Unexpected argument types. Expected dict.".to_string())?,
                            Some(Json::Obj(o)) => Json::Obj(o.clone()),
                            _ => Json::Null,
                        };
                        if let Some(kv) = args.obj() {
                            for (an, av) in kv {
                                out.push_str(&format!("<parameter={an}>\n"));
                                match av {
                                    Json::Str(s) => out.push_str(s),
                                    v => out.push_str(&v.dump_spaced()),
                                }
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let c = content_text(m.get("content"), &mut images);
                out.push_str(&format!("<|im_start|>tool\n{c}\n<|im_end|>\n"));
            }
            other => return Err(format!("Unexpected message role {other}. Supported roles are system, developer, user, assistant and tool.")),
        }
    }
    if o.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    Ok((out, images))
}

/// messages (OpenAI format) -> prompt text. Returns (prompt, image urls in order).
pub fn render(messages: &[Json], tools: Option<&[Json]>, o: &ChatOpts) -> Result<(String, Vec<String>), String> {
    if o.family == Family::DeepSeek41 {
        return render_ds41(messages, tools, o);
    }
    if o.family == Family::Qwen4 {
        return render_qwen4(messages, tools, o);
    }
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }
    let mut out = String::new();
    let mut images = vec![];
    let reasoning = if o.enable_thinking {
        match o.reasoning_effort.as_str() {
            "xhigh" | "" => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            "low" => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            "medium" => "",
            e => return Err(format!("Unexpected reasoning effort {e}. Supported types are xhigh (default), medium, and low.")),
        }
    } else {
        ""
    };
    let role = |m: &Json| m.get("role").and_then(|r| r.str()).unwrap_or("").to_string();
    let first_system = role(&messages[0]) == "system";
    let tools = tools.filter(|t| !t.is_empty());
    if let Some(tools) = tools {
        out.push_str("<|im_start|>system\n");
        if !reasoning.is_empty() {
            out.push_str(reasoning);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            out.push('\n');
            out.push_str(&t.dump_spaced());
        }
        out.push_str("\n</tools>");
        out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if first_system {
            let mut im = vec![];
            let c = content_text(messages[0].get("content"), &mut im);
            let c = trim(&c);
            if !c.is_empty() {
                out.push_str("\n\n");
                out.push_str(c);
            }
        }
        out.push_str("<|im_end|>\n");
    } else if first_system {
        let mut im = vec![];
        let c = content_text(messages[0].get("content"), &mut im);
        let c = trim(&c);
        if !c.is_empty() {
            out.push_str("<|im_start|>system\n");
            if !reasoning.is_empty() {
                out.push_str(reasoning);
                out.push_str("\n\n");
            }
            out.push_str(c);
            out.push_str("<|im_end|>\n");
        } else if !reasoning.is_empty() {
            out.push_str(&format!("<|im_start|>system\n{reasoning}<|im_end|>\n"));
        }
    } else if !reasoning.is_empty() {
        out.push_str(&format!("<|im_start|>system\n{reasoning}<|im_end|>\n"));
    }
    // index of the last real user query (tool responses do not count)
    let mut last_query = None;
    for (i, m) in messages.iter().enumerate().rev() {
        if role(m) == "user" {
            let mut im = vec![];
            let c = content_text(m.get("content"), &mut im);
            let c = trim(&c);
            if !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) {
                last_query = Some(i);
                break;
            }
        }
    }
    let Some(last_query) = last_query else { return Err("No user query found in messages.".into()) };
    for (i, m) in messages.iter().enumerate() {
        let r = role(m);
        let c = content_text(m.get("content"), &mut images);
        let c = trim(&c).to_string();
        match r.as_str() {
            "system" => {
                if i != 0 {
                    return Err("System message must be at the beginning.".into());
                }
            }
            "user" => out.push_str(&format!("<|im_start|>user\n{c}<|im_end|>\n")),
            "assistant" => {
                let rc = m.get("reasoning_content").and_then(|x| x.str()).unwrap_or("").trim().to_string();
                if o.preserve_thinking.unwrap_or(true) || i > last_query {
                    out.push_str(&format!("<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{c}"));
                } else {
                    out.push_str(&format!("<|im_start|>assistant\n{c}"));
                }
                if let Some(calls) = m.get("tool_calls").and_then(|t| t.arr()) {
                    for (k, tc) in calls.iter().enumerate() {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|n| n.str()).unwrap_or("");
                        if k == 0 {
                            if !c.trim().is_empty() {
                                out.push_str(&format!("\n\n<tool_call>\n<function={name}>\n"));
                            } else {
                                out.push_str(&format!("<tool_call>\n<function={name}>\n"));
                            }
                        } else {
                            out.push_str(&format!("\n<tool_call>\n<function={name}>\n"));
                        }
                        // arguments may be a JSON string (OpenAI) or an object
                        let args = match f.get("arguments") {
                            Some(Json::Str(s)) if !s.is_empty() => Json::parse(s).unwrap_or(Json::Null),
                            Some(Json::Obj(o)) => Json::Obj(o.clone()),
                            _ => Json::Null,
                        };
                        if let Some(kv) = args.obj() {
                            for (an, av) in kv {
                                out.push_str(&format!("<parameter={an}>\n"));
                                match av {
                                    Json::Str(s) => out.push_str(s),
                                    v => out.push_str(&v.dump_spaced()),
                                }
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_tool = i > 0 && role(&messages[i - 1]) == "tool";
                if !prev_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str(&format!("\n<tool_response>\n{c}\n</tool_response>"));
                let next_tool = i + 1 < messages.len() && role(&messages[i + 1]) == "tool";
                if !next_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => return Err(format!("Unexpected message role {other}.")),
        }
    }
    if o.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        out.push_str(if o.enable_thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" });
    }
    Ok((out, images))
}

// ------------------------------------------------------------------------------------------------ output parsing

/// One parsed tool call (OpenAI shape: arguments as a JSON string).
#[derive(Clone, Debug)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// value text of a <parameter=..> block -> JSON value, by the type the tool's JSON schema declares for it (as
/// llama.cpp's Qwen XML tool-call parser does); without a schema: JSON if it parses, else the raw string
fn param_value(v: &str, ty: Option<&str>) -> Json {
    let t = v.trim();
    let boolean = |x: &str| match x.to_ascii_lowercase().as_str() {
        "true" => Some(Json::Bool(true)),
        "false" => Some(Json::Bool(false)),
        _ => None,
    };
    match ty {
        Some("string") => Json::Str(v.to_string()),
        Some("integer") | Some("number") => t.parse::<f64>().map(Json::Num).unwrap_or_else(|_| Json::Str(v.to_string())),
        Some("boolean") => boolean(t).unwrap_or_else(|| Json::Str(v.to_string())),
        Some("null") if t.eq_ignore_ascii_case("null") || t == "None" => Json::Null,
        Some("array") | Some("object") => Json::parse(t)
            .or_else(|_| Json::parse(&t.replace('\'', "\"").replace("True", "true").replace("False", "false").replace("None", "null")))
            .unwrap_or_else(|_| Json::Str(v.to_string())),
        _ => {
            if let Ok(j) = Json::parse(t) {
                if !matches!(j, Json::Str(_)) {
                    return j;
                }
            }
            if let Some(b) = boolean(t) {
                return b;
            }
            Json::Str(v.to_string())
        }
    }
}

/// declared JSON-schema type of parameter `p` of function `f` in the request's tools
fn param_type<'a>(tools: Option<&'a [Json]>, f: &str, p: &str) -> Option<&'a str> {
    let t = tools?.iter().find(|t| t.path(&["function", "name"]).or_else(|| t.get("name")).and_then(|n| n.str()) == Some(f))?;
    let params = t.path(&["function", "parameters"]).or_else(|| t.get("parameters"))?;
    match params.path(&["properties", p, "type"])? {
        Json::Str(s) => Some(s.as_str()),
        Json::Arr(a) => a.iter().filter_map(|x| x.str()).find(|x| *x != "null"),
        _ => None,
    }
}

/// `<tool_call>\n<function=NAME>\n<parameter=P>\nV\n</parameter>\n</function>\n</tool_call>` (also tolerates the
/// JSON form {"name": .., "arguments": ..} inside <tool_call>)
pub fn parse_tool_calls(text: &str, tools: Option<&[Json]>) -> Vec<ToolCall> {
    if text.contains(DSML) {
        return parse_dsml(text);
    }
    let mut out = vec![];
    let mut rest = text;
    while let Some(a) = rest.find("<tool_call>") {
        let body_start = a + "<tool_call>".len();
        let (body, next) = match rest[body_start..].find("</tool_call>") {
            Some(e) => (&rest[body_start..body_start + e], &rest[body_start + e + "</tool_call>".len()..]),
            None => (&rest[body_start..], ""),
        };
        let b = body.trim();
        if let Some(fs) = b.find("<function=") {
            let after = &b[fs + "<function=".len()..];
            let ne = after.find('>').unwrap_or(after.len());
            let name = after[..ne].trim().to_string();
            let mut args: Vec<(String, Json)> = vec![];
            let mut ps = &after[(ne + 1).min(after.len())..];
            while let Some(p) = ps.find("<parameter=") {
                let pa = &ps[p + "<parameter=".len()..];
                let pe = pa.find('>').unwrap_or(pa.len());
                let pname = pa[..pe].trim().to_string();
                let val_start = (pe + 1).min(pa.len());
                let vend = pa[val_start..].find("</parameter>").map(|x| val_start + x).unwrap_or(pa.len());
                let mut val = &pa[val_start..vend];
                val = val.strip_prefix('\n').unwrap_or(val);
                val = val.strip_suffix('\n').unwrap_or(val);
                let ty = param_type(tools, &name, &pname);
                args.push((pname, param_value(val, ty)));
                ps = &pa[(vend + "</parameter>".len()).min(pa.len())..];
            }
            out.push(ToolCall { name, arguments: Json::Obj(args).dump() });
        } else if let Ok(j) = Json::parse(b) {
            let name = j.get("name").and_then(|n| n.str()).unwrap_or("").to_string();
            let args = j.get("arguments").map(|a| match a {
                Json::Str(s) => s.clone(),
                v => v.dump(),
            }).unwrap_or_else(|| "{}".into());
            out.push(ToolCall { name, arguments: args });
        }
        rest = next;
    }
    out
}

/// Incremental splitter of the generated text: reasoning (up to </think>) / content / tool-call section.
/// Markers that may still be incomplete at the end of the text are held back.
pub struct Splitter {
    marker: &'static str,
    in_think: bool,
    in_tools: bool,
    buf: String,
    pub reasoning: String,
    pub content: String,
    pub tool_text: String,
}

pub enum Piece {
    Reasoning(String),
    Content(String),
}

impl Splitter {
    pub fn new(thinking: bool) -> Splitter {
        Self::with_marker(thinking, "<tool_call>")
    }
    pub fn with_marker(thinking: bool, marker: &'static str) -> Splitter {
        Splitter { marker, in_think: thinking, in_tools: false, buf: String::new(), reasoning: String::new(), content: String::new(), tool_text: String::new() }
    }

    /// longest suffix of `s` that is a proper prefix of `m`
    fn partial(s: &str, m: &str) -> usize {
        (1..m.len().min(s.len() + 1)).rev().find(|&k| s.ends_with(&m[..k]) && s.is_char_boundary(s.len() - k)).unwrap_or(0)
    }

    pub fn push(&mut self, text: &str, out: &mut Vec<Piece>) {
        self.buf.push_str(text);
        loop {
            if self.in_tools {
                self.tool_text.push_str(&self.buf);
                self.buf.clear();
                return;
            }
            if self.in_think {
                if let Some(p) = self.buf.find("</think>") {
                    let r = self.buf[..p].to_string();
                    if !r.is_empty() {
                        self.reasoning.push_str(&r);
                        out.push(Piece::Reasoning(r));
                    }
                    let mut rest = self.buf[p + "</think>".len()..].to_string();
                    while rest.starts_with('\n') {
                        rest.remove(0);
                    }
                    self.buf = rest;
                    self.in_think = false;
                    continue;
                }
                let keep = Self::partial(&self.buf, "</think>");
                let emit = self.buf[..self.buf.len() - keep].to_string();
                if !emit.is_empty() {
                    self.reasoning.push_str(&emit);
                    out.push(Piece::Reasoning(emit));
                }
                self.buf = self.buf[self.buf.len() - keep..].to_string();
                return;
            }
            if let Some(p) = self.buf.find(self.marker) {
                let c = self.buf[..p].trim_end().to_string();
                if !c.is_empty() {
                    self.content.push_str(&c);
                    out.push(Piece::Content(c));
                }
                self.tool_text.push_str(&self.buf[p..]);
                self.buf.clear();
                self.in_tools = true;
                return;
            }
            let keep = Self::partial(&self.buf, self.marker);
            let mut emit = self.buf[..self.buf.len() - keep].to_string();
            if self.content.is_empty() {
                // no leading whitespace at the start of the answer (after </think>)
                let t = emit.trim_start().len();
                if t == 0 && keep == 0 {
                    self.buf.clear();
                    return;
                }
                emit = emit[emit.len() - t..].to_string();
            }
            if !emit.is_empty() {
                self.content.push_str(&emit);
                out.push(Piece::Content(emit));
            }
            self.buf = self.buf[self.buf.len() - keep..].to_string();
            return;
        }
    }

    /// end of generation: flush held-back text
    pub fn finish(&mut self, out: &mut Vec<Piece>) {
        let rest = std::mem::take(&mut self.buf);
        if rest.is_empty() {
            return;
        }
        if self.in_tools {
            self.tool_text.push_str(&rest);
        } else if self.in_think {
            self.reasoning.push_str(&rest);
            out.push(Piece::Reasoning(rest));
        } else {
            self.content.push_str(&rest);
            out.push(Piece::Content(rest));
        }
    }
}

pub fn tool_call_json(i: usize, id: &str, tc: &ToolCall) -> Json {
    obj(vec![("index", Json::n(i as f64)), ("id", Json::s(id)), ("type", Json::s("function")),
             ("function", obj(vec![("name", Json::s(&tc.name)), ("arguments", Json::s(&tc.arguments))]))])
}
