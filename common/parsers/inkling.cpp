#include "parsers.h"

bool is_inkling_template(const std::string & src) {
    return src.find("<|message_user|>") != std::string::npos &&
           src.find("<|content_image|>") != std::string::npos;
}

// the template makes one message block per content part, but a media marker comes inside the text of a message
// <header><|content_text|>{media}text<|end_message|> --> <header>{media}<|end_message|><header><|content_text|>text<|end_message|>
static void inkling_split_media(
        std::string & prompt,
        const std::vector<std::pair<std::string, std::string>> & replacements) {
    const std::string TEXT = "<|content_text|>";
    const std::string END  = "<|end_message|>";

    if (replacements.empty()) {
        return;
    }

    auto find_next = [&](const std::string & s, size_t start, size_t limit, size_t & match_idx) -> size_t {
        size_t best = std::string::npos;
        for (size_t i = 0; i < replacements.size(); ++i) {
            const auto & needle = replacements[i].first;
            if (needle.empty()) {
                continue;
            }
            const size_t p = s.find(needle, start);
            if (p != std::string::npos && p + needle.size() <= limit && p < best) {
                best      = p;
                match_idx = i;
            }
        }
        return best;
    };

    size_t dummy = 0;
    if (find_next(prompt, 0, prompt.size(), dummy) == std::string::npos) {
        return;
    }

    std::string out;
    out.reserve(prompt.size() + 64);

    size_t pos = 0;
    while (pos < prompt.size()) {
        size_t first_idx = 0;
        const size_t media_beg = find_next(prompt, pos, prompt.size(), first_idx);
        if (media_beg == std::string::npos) {
            break;
        }

        // Locate the enclosing <|message_*|><|content_text|>...<|end_message|> block that owns media_beg.
        // Finding the real closing <|end_message|> right before the next <|message_ (or EOF) ensures
        // quoted <|end_message|> literals inside user text cannot skip or leak a real media nonce.
        const size_t text_pos   = prompt.rfind(TEXT, media_beg);
        const size_t header_pos = (text_pos != std::string::npos && text_pos >= pos)
                                      ? prompt.rfind("<|message_", text_pos)
                                      : std::string::npos;

        if (text_pos == std::string::npos || text_pos < pos || header_pos == std::string::npos || header_pos < pos) {
            // Nonce is outside a <|content_text|> block: replace in place so it never leaks.
            out.append(prompt, pos, media_beg - pos);
            out += replacements[first_idx].second;
            pos = media_beg + replacements[first_idx].first.size();
            continue;
        }

        const size_t body_pos = text_pos + TEXT.size();
        const size_t after_first = media_beg + replacements[first_idx].first.size();
        const size_t next_msg = prompt.find("<|message_", after_first);
        const size_t search_limit = (next_msg == std::string::npos) ? prompt.size() : next_msg;
        size_t end_pos = std::string::npos;
        if (search_limit >= END.size()) {
            const size_t cand = prompt.rfind(END, search_limit - END.size());
            if (cand != std::string::npos && cand >= after_first) {
                end_pos = cand;
            }
        }
        if (end_pos == std::string::npos) {
            // Unterminated block: still replace the nonce in place so it never leaks.
            out.append(prompt, pos, media_beg - pos);
            out += replacements[first_idx].second;
            pos = after_first;
            continue;
        }

        out.append(prompt, pos, header_pos - pos);
        const std::string header = prompt.substr(header_pos, text_pos - header_pos);
        const std::string body   = prompt.substr(body_pos, end_pos - body_pos);

        size_t cur = 0;
        while (cur < body.size()) {
            size_t idx = 0;
            const size_t beg      = find_next(body, cur, body.size(), idx);
            const bool   is_media = beg == cur;
            const size_t len      = is_media ? replacements[idx].first.size()
                                             : (beg == std::string::npos ? body.size() - cur : beg - cur);
            out += header;
            if (is_media) {
                out += replacements[idx].second;
            } else {
                out += TEXT;
                out.append(body, cur, len);
            }
            out += END;
            cur += len;
        }

        pos = end_pos + END.size();
    }

    out.append(prompt, pos, std::string::npos);
    prompt = std::move(out);
}

void inkling_finalize_media_prompt(std::string & prompt, const autoparser::generation_params & inputs) {
    if (!inputs.media_nonces.empty()) {
        inkling_split_media(prompt, inputs.media_nonces);
    } else if (!inputs.has_typed_content) {
        inkling_split_media(prompt, { { "<__media__>", "<__media__>" } });
    }
}

// Inkling 1 and 2 - the assistant turn is a list of blocks, all closed by <|end_message|>:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
common_chat_params common_chat_params_init_inkling(const common_chat_template &          tmpl,
                                                   const autoparser::generation_params & inputs) {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    inkling_finalize_media_prompt(data.prompt, inputs);

    const std::string HEADER    = "<|message_model|>";
    const std::string THINK     = "<|content_thinking|>";
    const std::string TEXT      = "<|content_text|>";
    const std::string TOOL_JSON = "<|content_invoke_tool_json|>";
    const std::string END       = "<|end_message|>";

    data.preserved_tokens = { HEADER, THINK, TEXT, TOOL_JSON, END };

    data.thinking_start_tag = THINK;
    data.thinking_end_tags  = { END };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, HEADER               },
        { COMMON_CHAT_ROLE_USER,      "<|message_user|>"   },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|message_system|>" },
        { COMMON_CHAT_ROLE_TOOL,      "<|message_tool|>"   },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt.clear();
        if (!msg.reasoning_content.empty()) {
            data.generation_prompt = HEADER + THINK + msg.reasoning_content;
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            if (!data.generation_prompt.empty()) {
                data.generation_prompt += END;
            }
            data.generation_prompt += HEADER + TEXT + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto use_tools           = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto header = p.literal(HEADER);
        auto end    = p.literal(END);

        auto think    = p.literal(THINK);
        auto thinking = p.rule("thinking", extract_reasoning ? think + p.reasoning(p.until(END)) + end :
                                                               p.atomic(p.content(think)) + p.content(p.until(END) + end));
        auto text     = p.rule("text", p.literal(TEXT) + p.content(p.until(END)) + end);

        if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            return p.zero_or_more(header + thinking) + header + p.literal(TEXT) + response_format + end;
        }

        auto blocks = p.zero_or_more(header + (thinking | text));

        if (!use_tools) {
            return blocks;
        }

        // the call takes the name in the JSON, paired with each declared tool's argument schema
        auto tool_json = p.literal(TOOL_JSON);
        auto tool_choice      = p.choice();
        auto tool_body_choice = p.choice();
        size_t tool_index = 0;
        foreach_function(inputs.tools, [&](const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            std::string  quoted   = json(name).dump();
            const auto   params   = common_chat_tool_parameters(function);
            const std::string idx = std::to_string(tool_index++);

            // The research model does not generate a tool name before the tool call token
            auto json_name = p.literal(quoted.substr(1, quoted.size() - 2));
            auto args      = p.tool_args(p.schema(p.json_object(), "tool-" + idx + "-schema", params));
            auto body      = p.tool_open(p.literal("{"))
                          << p.json_member("name", p.literal("\"") + p.tool_name(json_name) + p.literal("\"")) << p.literal(",")
                          << p.json_member("args", args) << p.tool_close(p.literal("}")) + end;

            tool_body_choice |= p.rule("tool-body-" + idx, p.tool(body));
            tool_choice      |= p.rule("tool-" + idx, p.tool(p.optional(p.literal(name)) + tool_json + body));
        });

        if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            auto calls = inputs.parallel_tool_calls ? tool_choice + p.zero_or_more(header + tool_choice) : tool_choice;
            return blocks + header + calls;
        }

        auto name  = p.until(TOOL_JSON);
        auto more  = inputs.parallel_tool_calls ? p.zero_or_more(header + tool_choice) : p.eps();
        auto calls = header + name + p.trigger_rule("tool-calls", tool_json + tool_body_choice + more);

        return blocks + p.optional(calls);
    });

    data.parser = parser.save();

    if (has_response_format || use_tools) {
        data.grammar_lazy = !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        if (data.grammar_lazy) {
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, TOOL_JSON },
            };
        }
    }

    return data;
}
