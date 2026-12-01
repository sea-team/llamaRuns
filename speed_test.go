package main

import (
	"testing"
	"time"
)

func TestSpeedMeter(t *testing.T) {
	s := newSpeedMeter()
	lines := []string{
		"0.29.989.581 I slot launch_slot_: id  0 | task 440 | processing task, is_child = 0",
		"3.59.950.508 I slot print_timing: id  0 | task 440 | prompt processing, n_tokens =   4096, progress = 0.12, t =   7.72 s / 530.29 tokens per second",
	}
	for _, l := range lines {
		s.feed(l)
	}
	st := s.snapshot()
	if st.State != "prompt" || st.Busy != 1 || st.PromptDone != 4096 || st.PromptPct != 0.12 || st.PromptTPS != 530.29 {
		t.Fatalf("处理提示：%+v", st)
	}
	// 生成：/slots 采样 n_decoded 10 → 40（1 秒）→ 70（1 秒）
	now := time.Now()
	for i, n := range []int{10, 40, 70} {
		s.sample(n, now.Add(time.Duration(i)*time.Second))
	}
	if st = s.snapshot(); st.State != "gen" || st.GenTokens != 70 || st.GenTPS < 29 || st.GenTPS > 31 {
		t.Fatalf("生成：%+v", st)
	}
	for _, l := range []string{
		"2.08.541.271 I slot print_timing: id  0 | task 3 | prompt eval time =    1497.28 ms /   531 tokens (    2.82 ms per token,   354.64 tokens per second)",
		"2.08.541.279 I slot print_timing: id  0 | task 3 |        eval time =     612.99 ms /    19 tokens (   34.06 ms per token,    29.36 tokens per second)",
		"2.08.541.409 I slot      release: id  0 | task 3 | stop processing: n_tokens = 549, truncated = 0",
	} {
		s.feed(l)
	}
	st = s.snapshot()
	if st.State != "idle" || st.Busy != 0 || st.Last == nil || st.Last.PromptTokens != 531 || st.Last.PromptTPS != 354.64 ||
		st.Last.GenTokens != 19 || st.Last.GenTPS != 29.36 {
		t.Fatalf("结束：%+v %+v", st, st.Last)
	}
}

func TestSlotDecoded(t *testing.T) {
	// 新版 next_token 为数组，旧版为对象（state 1 表示处理中）
	n, busy, ok := slotDecoded([]byte(`[{"id":0,"is_processing":true,"next_token":[{"n_decoded":12}]},{"id":1,"is_processing":false,"next_token":[{"n_decoded":99}]}]`))
	if !ok || n != 12 || busy != 1 {
		t.Fatalf("新版：%d %d %v", n, busy, ok)
	}
	n, busy, ok = slotDecoded([]byte(`[{"id":0,"state":1,"next_token":{"n_decoded":7}},{"id":1,"state":0,"next_token":{"n_decoded":3}}]`))
	if !ok || n != 7 || busy != 1 {
		t.Fatalf("旧版：%d %d %v", n, busy, ok)
	}
}
