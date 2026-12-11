+++
category = "bug-fixes"
area = "general"
+++

Reconfiguring a `Surface` on the same device now transitions the existing swapchain instead of destroying it first, avoiding black frames and reducing the cost of runtime resolution/refresh-rate switches. If a reconfigure fails, wgpu attempts to restore the previous configuration so the surface keeps presenting.
