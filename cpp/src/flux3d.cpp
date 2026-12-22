// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "flux3_engine.hpp"

using namespace ttflux3;

static std::atomic<bool> g_stop{false};
static constexpr size_t MAX_BODY_BYTES = 128ULL * 1024ULL * 1024ULL;
static constexpr size_t MAX_HDR_BYTES  = 64ULL * 1024ULL;

static void handle_sig(int sig) {
    (void)sig;
    g_stop.store(true);
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

static void send_json(int fd, int code, const char* reason, const nlohmann::json& j) {
    std::string body = j.dump();
    std::string hdr =
        "HTTP/1.1 " + std::to_string(code) + " " + reason + "\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr.data(), hdr.size());
    send_all(fd, body.data(), body.size());
}

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

template <typename T>
static T opt_val(const nlohmann::json& j, const char* key, T def) {
    if (!j.contains(key) || j[key].is_null()) return def;
    return j[key].get<T>();
}

static std::vector<ImageRGB> decode_refs_json(const nlohmann::json& req) {
    std::vector<ImageRGB> refs;
    size_t n_paths = (req.contains("ref_paths") && req["ref_paths"].is_array()) ? req["ref_paths"].size() : 0;
    size_t n_b64   = (req.contains("ref_b64")   && req["ref_b64"].is_array())   ? req["ref_b64"].size()   : 0;
    if (n_paths + n_b64 > size_t(Flux3CppEngine::MAX_REFS)) {
        throw std::invalid_argument("too many ref images, max is 10");
    }
    if (n_paths > 0) {
        for (const auto& p : req["ref_paths"]) {
            if (!p.is_string()) throw std::invalid_argument("ref_paths elements must be strings");
            refs.push_back(load_image_file(p.get<std::string>()));
        }
    }
    if (n_b64 > 0) {
        for (const auto& b : req["ref_b64"]) {
            if (!b.is_string()) throw std::invalid_argument("ref_b64 elements must be strings");
            auto raw = base64_decode(b.get<std::string>());
            refs.push_back(load_image_memory(raw.data(), raw.size()));
        }
    }
    return refs;
}

static void handle_client(int fd, Flux3CppEngine* eng) {
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};

    timeval tv{300, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    // Read headers until \r\n\r\n
    std::string raw;
    raw.reserve(4096);
    size_t hdr_end = std::string::npos;
    char buf[8192];
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > MAX_HDR_BYTES) {
            send_json(fd, 400, "Bad Request", {{"ok", false}, {"error", "headers too large"}});
            return;
        }
    }

    // Parse request line
    size_t rl_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, rl_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        send_json(fd, 400, "Bad Request", {{"ok", false}, {"error", "malformed request line"}});
        return;
    }
    std::string method = req_line.substr(0, sp1);
    std::string path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path = path.substr(0, qpos);

    // Parse headers
    size_t content_len = 0;
    bool has_cl = false;
    bool expect_100 = false;
    size_t pos = rl_end + 2;
    while (pos < hdr_end) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos || nl > hdr_end) nl = hdr_end;
        std::string line = raw.substr(pos, nl - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, col));
            std::string v = line.substr(col + 1);
            size_t vs = v.find_first_not_of(" \t");
            if (vs != std::string::npos) v = v.substr(vs);
            if (k == "content-length") {
                try { content_len = std::stoull(v); has_cl = true; } catch (...) {
                    send_json(fd, 400, "Bad Request", {{"ok", false}, {"error", "invalid Content-Length"}});
                    return;
                }
            } else if (k == "expect" && to_lower_ascii(v).find("100-continue") != std::string::npos) {
                expect_100 = true;
            }
        }
        pos = nl + 2;
    }

    if (method == "GET") {
        if (path == "/health") {
            send_json(fd, 200, "OK", eng->health_json());
            return;
        }
        if (path == "/profiles") {
            send_json(fd, 200, "OK", Flux3CppEngine::profiles_json());
            return;
        }
        send_json(fd, 404, "Not Found", {{"ok", false}, {"error", "unknown endpoint " + path}});
        return;
    }

    if (method != "POST" || (path != "/generate" && path != "/upsample")) {
        send_json(fd, 404, "Not Found", {{"ok", false}, {"error", "unknown endpoint " + path}});
        return;
    }

    if (!has_cl || content_len == 0 || content_len > MAX_BODY_BYTES) {
        send_json(fd, 400, "Bad Request", {{"ok", false}, {"error", "request body size out of bounds"}});
        return;
    }

    if (expect_100) {
        const char* c100 = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(fd, c100, std::strlen(c100));
    }

    std::string body = raw.substr(hdr_end + 4);
    body.reserve(content_len);
    while (body.size() < content_len) {
        size_t need = content_len - body.size();
        ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), need), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return;
        }
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len) body.resize(content_len);

    try {
        nlohmann::json req;
        try {
            req = nlohmann::json::parse(body);
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("malformed JSON body: ") + e.what());
        }
        if (!req.is_object()) throw std::invalid_argument("JSON body must be an object");
        if (!req.contains("prompt") || !req["prompt"].is_string())
            throw std::invalid_argument("missing required string field 'prompt'");

        auto refs = decode_refs_json(req);

        if (path == "/upsample") {
            int max_new = opt_val<int>(req, "max_new_tokens", opt_val<int>(req, "pup_max_new_tokens", 512));
            int ref_area = opt_val<int>(req, "ref_area", 262144);
            auto res = eng->upsample(req["prompt"].get<std::string>(), refs, max_new, ref_area);
            send_json(fd, 200, "OK", {
                {"ok", true},
                {"upsampled_prompt", res.upsampled_prompt},
                {"metrics", res.metrics},
            });
            return;
        }

        // POST /generate
        GenerateRequest gr;
        gr.prompt = req["prompt"].get<std::string>();
        gr.width  = opt_val<int>(req, "width", 2048);
        gr.height = opt_val<int>(req, "height", 1120);
        gr.seed   = static_cast<uint64_t>(opt_val<int64_t>(req, "seed", 2601));
        gr.profile = opt_val<std::string>(req, "profile", "ultra");
        gr.ref_images = std::move(refs);
        gr.ref_area = opt_val<int>(req, "ref_area", 262144);
        gr.auto_upsample = opt_val<bool>(req, "auto_upsample", false);
        gr.pup_max_new_tokens = opt_val<int>(req, "pup_max_new_tokens", 512);

        auto res = eng->generate(gr);
        if (req.contains("out_path") && req["out_path"].is_string() && !req["out_path"].get<std::string>().empty()) {
            save_png_file(res.image, req["out_path"].get<std::string>(), 1);
        }
        nlohmann::json resp = {{"ok", true}, {"metrics", res.metrics}};
        if (opt_val<bool>(req, "return_png", true)) {
            auto png_bytes = encode_png_memory(res.image, 1);
            resp["png_b64"] = base64_encode(png_bytes.data(), png_bytes.size());
        }
        send_json(fd, 200, "OK", resp);
    } catch (const std::invalid_argument& e) {
        send_json(fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
    } catch (const nlohmann::json::exception& e) {
        send_json(fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "HTTP 500 error on %s: %s\n", path.c_str(), e.what());
        std::fflush(stderr);
        send_json(fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}});
    }
}

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8199;
    bool warmup = false;
    EngineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--weights-dir" && i + 1 < argc) cfg.weights_dir = argv[++i];
        else if (a == "--kernel-dir" && i + 1 < argc) cfg.kernel_dir = argv[++i];
        else if (a == "--te-tok" && i + 1 < argc) cfg.te_tok_path = argv[++i];
        else if (a == "--pup-tok" && i + 1 < argc) cfg.pup_tok_path = argv[++i];
        else if (a == "--pup-sys" && i + 1 < argc) cfg.pup_sys_path = argv[++i];
        else if (a == "--te-bfp8") cfg.te_bfp8_overlay = cfg.weights_dir + "/flux3_textenc_mlp_bfp8.ttflux3";
        else if (a == "--no-pup") cfg.load_pup = false;
        else if (a == "--warmup") warmup = true;
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGPIPE, SIG_IGN);

    Flux3CppEngine eng(cfg);
    auto lb = eng.open();
    std::printf("FLUX3D C++20 ZERO-PYTHON READY in %.2fs | open=%.2fs xfmr=%.2fs vae_d=%.2fs vae_e=%.2fs te=%.2fs pup=%.2fs | DRAM alloc=%.1f MiB FREE=%.1f MiB / %.1f MiB\n",
                lb.total_s, lb.open_mesh_s, lb.flux3_s, lb.vae_dec_s, lb.vae_enc_s, lb.textenc_s, lb.pup_s,
                lb.dram.allocated_mib, lb.dram.free_mib, lb.dram.total_mib);
    std::fflush(stdout);

    if (warmup) {
        eng.warmup_default_traces();
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) throw std::runtime_error("socket() failed");
    int reuse = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0" || host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(srv);
        throw std::runtime_error("Invalid bind host: " + host);
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(srv);
        throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port) + " (" + std::strerror(errno) + ")");
    }
    if (::listen(srv, 64) < 0) {
        ::close(srv);
        throw std::runtime_error("listen() failed");
    }

    std::printf("HTTP server listening on http://%s:%d (GET /health, /profiles; POST /generate, /upsample)\n",
                host.c_str(), port);
    std::fflush(stdout);

    while (!g_stop.load()) {
        pollfd pfd{srv, POLLIN, 0};
        int rc = ::poll(&pfd, 1, 100);
        if (rc <= 0) continue;
        if (pfd.revents & POLLIN) {
            int cfd = ::accept(srv, nullptr, nullptr);
            if (cfd >= 0) {
                std::thread(handle_client, cfd, &eng).detach();
            }
        }
    }

    std::printf("Signal received, shutting down flux3d cleanly...\n");
    std::fflush(stdout);
    ::close(srv);
    eng.close();
    std::printf("flux3d closed cleanly.\n");
    return 0;
}
