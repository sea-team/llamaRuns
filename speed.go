package main

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// 实例的实时 token 速度：
//   - 提示处理（预填充）：llama-server 定期打印进度行（prompt processing … tokens per second），直接解析；
//   - 生成：日志只在结束时打印 eval time，生成过程中每秒查询 /slots 的 n_decoded，按增量计算；
//   - 每次请求结束时记录 prompt eval / eval 的最终统计，作为“上次”速度。

// SpeedStat 是返回给前端的速度信息。
type SpeedStat struct {
	State      string      `json:"state"`                // idle / prompt（处理提示）/ gen（生成中）
	Busy       int         `json:"busy"`                 // 正在处理请求的槽位数
	PromptDone int         `json:"promptDone,omitempty"` // 处理提示：已处理 token
	PromptPct  float64     `json:"promptPct,omitempty"`  // 处理提示：进度 0~1
	PromptTPS  float64     `json:"promptTps,omitempty"`  // 处理提示：当前速度
	GenTPS     float64     `json:"genTps,omitempty"`     // 生成：当前速度（多个槽位为总和）
	GenTokens  int         `json:"genTokens,omitempty"`  // 生成：已生成 token
	Last       *LastTiming `json:"last,omitempty"`       // 上一次请求的最终统计
	SlotsAPI   bool        `json:"slotsApi"`             // /slots 可用（否则生成中只显示上次速度）
}

// LastTiming 是一次请求结束时 llama-server 打印的统计。
type LastTiming struct {
	PromptTokens int       `json:"promptTokens"`
	PromptTPS    float64   `json:"promptTps"`
	GenTokens    int       `json:"genTokens"`
	GenTPS       float64   `json:"genTps"`
	At           time.Time `json:"at"`
}

var (
	spdProgRe   = regexp.MustCompile(`prompt processing, n_tokens\s*=\s*(\d+), progress\s*=\s*([\d.]+), t\s*=\s*[\d.]+ s / ([\d.]+) tokens per second`)
	spdPromptRe = regexp.MustCompile(`prompt eval time\s*=\s*[\d.]+ ms /\s*(\d+) tokens.*?([\d.]+) tokens per second`)
	spdEvalRe   = regexp.MustCompile(`\beval time\s*=\s*[\d.]+ ms /\s*(\d+) tokens.*?([\d.]+) tokens per second`)
	spdLaunchRe = regexp.MustCompile(`launch_slot_.*processing task`)
	spdRelRe    = regexp.MustCompile(`slot\s+release:`)
)

type speedMeter struct {
	mu   sync.Mutex
	st   SpeedStat
	last LastTiming
	wake chan struct{} // 开始处理请求时唤醒 /slots 轮询

	// 生成速度采样
	prevN  int
	prevAt time.Time
}

func newSpeedMeter() *speedMeter {
	return &speedMeter{st: SpeedStat{State: "idle", SlotsAPI: true}, wake: make(chan struct{}, 1)}
}

func atof(s string) float64 { v, _ := strconv.ParseFloat(s, 64); return v }

// feed 解析一行日志。
func (s *speedMeter) feed(line string) {
	if !strings.Contains(line, "slot") && !strings.Contains(line, "eval time") {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case spdLaunchRe.MatchString(line):
		s.st.Busy++
		if s.st.State == "idle" {
			s.st.State, s.st.PromptDone, s.st.PromptPct, s.st.PromptTPS, s.st.GenTPS, s.st.GenTokens = "prompt", 0, 0, 0, 0, 0
			s.prevN, s.prevAt = 0, time.Time{}
		}
		select {
		case s.wake <- struct{}{}:
		default:
		}
	case spdProgRe.MatchString(line):
		m := spdProgRe.FindStringSubmatch(line)
		s.st.State = "prompt"
		s.st.PromptDone, _ = strconv.Atoi(m[1])
		s.st.PromptPct, s.st.PromptTPS = atof(m[2]), atof(m[3])
	case spdPromptRe.MatchString(line):
		m := spdPromptRe.FindStringSubmatch(line)
		s.last = LastTiming{At: time.Now()}
		s.last.PromptTokens, _ = strconv.Atoi(m[1])
		s.last.PromptTPS = atof(m[2])
	case spdEvalRe.MatchString(line):
		m := spdEvalRe.FindStringSubmatch(line)
		s.last.GenTokens, _ = strconv.Atoi(m[1])
		s.last.GenTPS = atof(m[2])
		s.last.At = time.Now()
		l := s.last
		s.st.Last = &l
	case spdRelRe.MatchString(line):
		if s.st.Busy > 0 {
			s.st.Busy--
		}
		if s.st.Busy == 0 {
			s.st.State, s.st.PromptDone, s.st.PromptPct, s.st.PromptTPS, s.st.GenTPS, s.st.GenTokens = "idle", 0, 0, 0, 0, 0
		}
	}
}

func (s *speedMeter) snapshot() *SpeedStat {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.st
	return &st
}

// slotDecoded 从 /slots 响应中取出正在处理的槽位已生成的 token 总数（兼容 next_token 为对象或数组的不同版本）。
func slotDecoded(body []byte) (n int, busy int, ok bool) {
	var slots []struct {
		IsProcessing bool            `json:"is_processing"`
		State        *int            `json:"state"` // 旧版：0 空闲，1 处理中
		NextToken    json.RawMessage `json:"next_token"`
	}
	if json.Unmarshal(body, &slots) != nil {
		return 0, 0, false
	}
	type nt struct {
		NDecoded int `json:"n_decoded"`
	}
	for _, sl := range slots {
		if !sl.IsProcessing && (sl.State == nil || *sl.State == 0) {
			continue
		}
		busy++
		var one nt
		var many []nt
		if json.Unmarshal(sl.NextToken, &many) == nil {
			for _, x := range many {
				n += x.NDecoded
			}
		} else if json.Unmarshal(sl.NextToken, &one) == nil {
			n += one.NDecoded
		}
	}
	return n, busy, true
}

// sample 记录一次 /slots 采样并更新生成速度（相邻采样的增量，指数平滑）。
func (s *speedMeter) sample(n int, at time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.st.State == "idle" {
		return
	}
	if n > 0 {
		s.st.State = "gen"
		s.st.GenTokens = n
	}
	if !s.prevAt.IsZero() && n > s.prevN && s.prevN > 0 {
		r := float64(n-s.prevN) / at.Sub(s.prevAt).Seconds()
		if s.st.GenTPS == 0 {
			s.st.GenTPS = r
		} else {
			s.st.GenTPS = s.st.GenTPS*0.5 + r*0.5
		}
	}
	if n < s.prevN { // 换了新请求
		s.st.GenTPS = 0
	}
	s.prevN, s.prevAt = n, at
}

// pollSlots 在实例处理请求期间每秒查询 /slots；接口不可用（旧版或 --no-slots）时停止轮询。
// enabled 对应设置“生成中显示实时速度”，关闭时不查询（随时生效）。
func (in *Instance) pollSlots(apiKey string, enabled func() bool) {
	s := in.speed
	host := in.Host
	if host == "0.0.0.0" || host == "::" || host == "" {
		host = "127.0.0.1"
	}
	url := "http://" + net.JoinHostPort(host, strconv.Itoa(in.Port)) + "/slots"
	client := &http.Client{Timeout: 2 * time.Second}
	for {
		select {
		case <-in.done:
			return
		case <-s.wake:
		}
		for {
			s.mu.Lock()
			busy := s.st.Busy > 0
			s.mu.Unlock()
			if !busy {
				break
			}
			if !enabled() {
				select {
				case <-in.done:
					return
				case <-time.After(time.Second):
				}
				continue
			}
			req, _ := http.NewRequest("GET", url, nil)
			if apiKey != "" {
				req.Header.Set("Authorization", "Bearer "+apiKey)
			}
			at := time.Now()
			if resp, err := client.Do(req); err == nil {
				body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
				resp.Body.Close()
				if resp.StatusCode == 404 || resp.StatusCode == 501 {
					s.mu.Lock()
					s.st.SlotsAPI = false
					s.mu.Unlock()
					return
				}
				if n, _, ok := slotDecoded(body); ok && resp.StatusCode == 200 {
					s.sample(n, at)
				}
			}
			select {
			case <-in.done:
				return
			case <-time.After(time.Second):
			}
		}
	}
}
