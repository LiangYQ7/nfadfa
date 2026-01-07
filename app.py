import json
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)


class AutomataHandler:
    def generate_dot(self, transitions, start_state, accept_states, label=""):
        """生成 Graphviz DOT 语言描述"""
        dot = [
            'digraph G {',
            'rankdir=LR;',
            'bgcolor="transparent";',
            'node [shape=circle, style=filled, fillcolor="white", fontname="Helvetica", penwidth=1.5];',
            'edge [fontname="Helvetica", fontsize=10];'
        ]

        if label:
            dot.append(f'labelloc="t"; label="{label}"; fontsize=15;')

        # 标记终止状态 (双圆圈)
        for state in accept_states:
            dot.append(f'"{state}" [shape=doublecircle, fillcolor="#e1f5fe"];')

        # 标记开始状态 (绿色箭头指向)
        dot.append('__start0 [shape=none, label="", width=0, height=0];')
        dot.append(f'__start0 -> "{start_state}" [color="#2e7d32", penwidth=2];')

        # 统一处理 transitions 为字典结构以便合并标签
        trans_dict = {}
        if isinstance(transitions, list):
            for t in transitions:
                src, inp, dst = t['from'], t['input'], t['to']
                inp = inp if inp else 'ε'
                if (src, dst) not in trans_dict: trans_dict[(src, dst)] = []
                trans_dict[(src, dst)].append(inp)
        elif isinstance(transitions, dict):
            for src, val in transitions.items():
                for char, dst in val.items():
                    inp = char if char else 'ε'
                    if (src, dst) not in trans_dict: trans_dict[(src, dst)] = []
                    trans_dict[(src, dst)].append(inp)

        # 合并相同起终点的边标签 (例如 a,b)
        for (src, dst), inputs in trans_dict.items():
            label_str = ",".join(sorted(list(set(inputs))))
            dot.append(f'"{src}" -> "{dst}" [label="{label_str}"];')

        dot.append('}')
        return "\n".join(dot)

    def _get_epsilon_closure(self, states, nfa_trans):
        """计算状态集合的 epsilon 闭包"""
        stack = list(states)
        closure = set(states)

        while stack:
            s = stack.pop()
            if (s, "") in nfa_trans:
                for next_s in nfa_trans[(s, "")]:
                    if next_s not in closure:
                        closure.add(next_s)
                        stack.append(next_s)
        return closure

    def nfa_to_dfa(self, nfa_data):
        """
        子集构造法 (包含 epsilon-closure 计算，并记录详细步骤)
        """
        nfa_trans = {}
        for t in nfa_data['transitions']:
            inp = t['input'] if t['input'] else ""
            k = (t['from'], inp)
            if k not in nfa_trans: nfa_trans[k] = set()
            nfa_trans[k].add(t['to'])

        alphabet = sorted(list(set(nfa_data['alphabet'])))

        # 初始状态闭包
        start_set = self._get_epsilon_closure({nfa_data['start_state']}, nfa_trans)
        start_node = frozenset(start_set)

        queue = [start_node]
        seen_states = {start_node: 'A'}
        dfa_transitions = {}
        dfa_table_log = []

        # 【关键修改 1】新增：详细计算步骤记录列表
        calculation_steps = []

        idx = 0
        state_counter = 1

        while idx < len(queue):
            current_set = queue[idx]
            current_name = seen_states[current_set]
            idx += 1

            row_log = {
                "state": current_name,
                "set": sorted(list(current_set)),
                "moves": {}
            }
            if current_name not in dfa_transitions: dfa_transitions[current_name] = {}

            for char in alphabet:
                # 3.1 Move运算
                direct_targets = set()
                for s in current_set:
                    if (s, char) in nfa_trans:
                        direct_targets.update(nfa_trans[(s, char)])

                # 3.2 Closure运算
                if direct_targets:
                    next_set = self._get_epsilon_closure(direct_targets, nfa_trans)
                    next_frozen = frozenset(next_set)
                else:
                    next_set = set()
                    next_frozen = frozenset()

                target_name = "∅"
                is_new = False

                if next_frozen:
                    if next_frozen not in seen_states:
                        new_name = chr(ord('A') + state_counter)
                        if state_counter > 25: new_name = f"S{state_counter}"
                        seen_states[next_frozen] = new_name
                        state_counter += 1
                        queue.append(next_frozen)
                        is_new = True

                    target_name = seen_states[next_frozen]
                    dfa_transitions[current_name][char] = target_name

                row_log["moves"][char] = target_name

                # 【关键修改 2】记录这一步的详细逻辑
                step_info = {
                    "current_state": current_name,
                    "current_set": sorted(list(current_set)),
                    "input_char": char,
                    "move_result": sorted(list(direct_targets)),
                    "closure_result": sorted(list(next_set)),
                    "target_state": target_name,
                    "is_new_state": is_new
                }
                calculation_steps.append(step_info)

            dfa_table_log.append(row_log)

        # 4. 终止状态判定
        dfa_accept = []
        nfa_accept_set = set(nfa_data['accept_states'])
        for s_set, name in seen_states.items():
            if not s_set.isdisjoint(nfa_accept_set):
                dfa_accept.append(name)

        dfa_res = {
            "states": list(seen_states.values()),
            "alphabet": alphabet,
            "transitions": dfa_transitions,
            "start_state": "A",
            "accept_states": dfa_accept
        }

        # 【关键修改 3】返回增加 steps 字段
        return dfa_res, dfa_table_log, calculation_steps

    def minimize_dfa(self, dfa_data):
        """分割法 (带详细日志)"""
        states = set(dfa_data['states'])
        accept = set(dfa_data['accept_states'])
        non_accept = states - accept

        partitions = []
        if non_accept: partitions.append(non_accept)
        if accept: partitions.append(accept)

        alphabet = dfa_data['alphabet']
        trans = dfa_data['transitions']

        logs = []
        step_count = 0

        while True:
            step_count += 1
            current_partition_list = [sorted(list(p)) for p in partitions]
            step_log = {
                "step": step_count,
                "partitions": current_partition_list,
                "details": []
            }

            new_partitions = []
            changed = False

            for group in partitions:
                if len(group) <= 1:
                    new_partitions.append(group)
                    continue

                splitter = {}

                for state in group:
                    signature = []
                    for char in alphabet:
                        target = trans.get(state, {}).get(char)
                        target_idx = -1
                        if target:
                            for i, p in enumerate(partitions):
                                if target in p:
                                    target_idx = i
                                    break
                        signature.append(target_idx)

                    sig_tuple = tuple(signature)
                    if sig_tuple not in splitter: splitter[sig_tuple] = []
                    splitter[sig_tuple].append(state)

                if len(splitter) > 1:
                    changed = True
                    reason_msg = f"分组 {sorted(list(group))} 被分割："
                    first_sig = list(splitter.keys())[0]
                    second_sig = list(splitter.keys())[1]
                    diff_char = ""
                    for idx, char in enumerate(alphabet):
                        if first_sig[idx] != second_sig[idx]:
                            diff_char = char
                            break

                    if diff_char:
                        reason_msg += f"在输入 '{diff_char}' 上跳转到了不同的组。"
                    else:
                        reason_msg += "在不同输入上跳转行为不一致。"

                    sub_details = []
                    for sig, sub_states in splitter.items():
                        rep_state = sub_states[0]
                        target_on_diff = trans.get(rep_state, {}).get(diff_char, "∅")
                        sub_details.append(f"状态 {sorted(sub_states)} (输入 '{diff_char}' -> {target_on_diff})")

                    step_log["details"].append(reason_msg + " 结果: " + " vs ".join(sub_details))

                    for sub_group in splitter.values():
                        new_partitions.append(set(sub_group))
                else:
                    new_partitions.append(group)

            logs.append(step_log)
            partitions = new_partitions
            if not changed:
                break

        min_state_map = {}
        min_states = []
        min_accept = []

        for p in partitions:
            p_list = sorted(list(p))
            new_name = "".join(p_list)
            min_states.append(new_name)
            for old_s in p:
                min_state_map[old_s] = new_name
            if not p.isdisjoint(accept):
                min_accept.append(new_name)

        min_trans = {}
        for old_s, new_s in min_state_map.items():
            if new_s not in min_trans:
                min_trans[new_s] = {}
                for char in alphabet:
                    target = trans.get(old_s, {}).get(char)
                    if target and target in min_state_map:
                        min_trans[new_s][char] = min_state_map[target]

        min_dfa = {
            "states": min_states,
            "alphabet": alphabet,
            "transitions": min_trans,
            "start_state": min_state_map[dfa_data['start_state']],
            "accept_states": min_accept
        }
        return min_dfa, logs


handler = AutomataHandler()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    try:
        data = request.json
        raw_json = data.get('fileContent') or data.get('manualInput')
        if not raw_json: return jsonify({"error": "无输入数据"}), 400

        nfa_json = json.loads(raw_json)

        # 1. NFA
        nfa_dot = handler.generate_dot(nfa_json['transitions'], nfa_json['start_state'], nfa_json['accept_states'],
                                       "Original NFA")

        # 2. DFA (注意：这里接收 3 个返回值)
        dfa_res, dfa_log, dfa_steps = handler.nfa_to_dfa(nfa_json)

        dfa_dot = handler.generate_dot(dfa_res['transitions'], dfa_res['start_state'], dfa_res['accept_states'],
                                       "Converted DFA")

        # 3. Min DFA
        min_res, min_log = handler.minimize_dfa(dfa_res)
        min_dot = handler.generate_dot(min_res['transitions'], min_res['start_state'], min_res['accept_states'],
                                       "Minimized DFA")

        return jsonify({
            "nfa_dot": nfa_dot,
            "dfa_dot": dfa_dot,
            "min_dot": min_dot,
            "dfa_log": dfa_log,
            "min_log": min_log,
            "dfa_steps": dfa_steps,  # 将步骤传给前端
            "min_dfa_data": min_res,  # 返回结构化的 Min-DFA 数据，供前端模拟使用
            "alphabet": dfa_res['alphabet']
        })

    except Exception as e:
        print(e)
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)