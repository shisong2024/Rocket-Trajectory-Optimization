# jpl_forward.py
#
# 将 astroquery.jplhorizons 的请求转发到国内可访问的镜像站点。
# 在原 JPL Horizons 调用代码中，仅需在 import astroquery 后添加一行：
#     import jpl_forward
# 即可自动完成 URL 重定向与 token 注入。

import os

from astroquery.jplhorizons import HorizonsClass

# 镜像站点地址与 token 通过环境变量提供（见 data/JPL_API.env，已加入 .gitignore）。
# 运行前请先执行:  source data/JPL_API.env
FORWARD_URL = os.environ.get("JPL_API", "http://8.216.49.176:18766/api/horizons.api")
FORWARD_TOKEN = os.environ.get("JPL_TOKEN", "")

_original_request = HorizonsClass._request


def _patched_request(self, method, url, params=None, **kwargs):
    if params is None:
        params = {}
    params["token"] = FORWARD_TOKEN
    url = FORWARD_URL
    return _original_request(self, method, url, params=params, **kwargs)


HorizonsClass._request = _patched_request
