! SPDX-License-Identifier: Apache-2.0
! Coupled rotor and modal blade equations of the physics world model.
!
! Blade equations are written in root axes: x downwind (flap), y edgewise, z to the tip. With the
! shaft direction a(beta) in these axes, the root axes turn at w = Omega*a - beta'*z. All inertia
! terms follow from one kinetic energy, so the rotor and the blades act on each other in pairs:
!
!   blade  q'' + (C + 2 S:[w]) q' + (K + S:X + Omega**2 cos(cone)**2 Kt + gz Kw) q = F + P'g - Z'X z
!   rotor  Jr Omega' + (moment of the blade motion relative to a rigid blade) = sum(Q + Qgravity) - Ts
!   shaft  theta' = Omega - omega_g/N, Ts = Ks theta + Cs theta', Jg omega_g' = Ts/N - Tg
!
! where [w] is the cross-product matrix, X = [w'] + [w]**2, and S, Z, P are inertia integrals of the
! mode shapes. The power is P = eta Tg omega_g. Only blade 1 carries the stiffness change h. Angles
! are in radians and all other quantities in SI units with mass-normalized modes.
module FAST_Farm_WorldModel_Physics
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
   use FAST_Farm_WorldModel, only: wp
   implicit none
   private
   integer, parameter, public :: nmode = 4, nblade = 3
   integer, parameter, public :: out_displacement = 1, out_velocity = 2, out_azimuth = 3, out_speed = 4, out_power = 5
   integer, parameter, public :: out_twist = 6, out_gen_speed = 7
   public :: RotorModel, RotorState, RotorInput, advance_interval, reverse_interval
   public :: static_start, reverse_start, observe_rotor, reverse_observe
   real(wp), parameter :: pi = acos(-1._wp), rpm = pi/30, degree = pi/180
   real(wp), parameter :: zhat(3) = [0._wp,0._wp,1._wp]
   ! Columns of the Jacobian of one blade: q, q', q'', then these scalars.
   integer, parameter :: jq = 0, jp = nmode, ja = 2*nmode
   integer, parameter :: jpsi = 3*nmode+1, jomega = jpsi+1, jaccel = jpsi+2, jpitch = jpsi+3, jrate = jpsi+4, jh = jpsi+5
   integer, parameter :: nr = nmode+1, ncol = jh, ny = nmode*nblade+1

   type RotorModel
      real(wp) :: dt, hmin, hmax, gear, efficiency, rotor_inertia, tilt, cone, gravity, psi0, omega0
      real(wp) :: generator_inertia, shaft_stiffness, shaft_damping
      integer :: substeps = 1
      ! Structure, its change with h, and the stiffening by centrifugal tension and by blade weight.
      real(wp), dimension(nmode,nmode) :: k0, kz, c0, cz, kt, kw
      ! Inertia integrals: S(k,l,i,j) of shape i along k and shape j along l, Z weighted with the
      ! radius, and P.
      real(wp) :: pair(3,3,nmode,nmode), arm(3,nmode), part(3,nmode)
      ! Prescribed rotors read psi and Omega from the inputs instead of integrating them.
      logical :: prescribed = .false.
      integer :: ny = 0
      character(48), allocatable :: output_name(:)
      real(wp), allocatable :: output_scale(:), weight(:,:)
      integer, allocatable :: kind(:), blade(:)
   end type

   ! State, state direction or state cotangent. v is the blade velocity relative to axes that turn
   ! with the rotor but not with the pitch, along the root axes. It stays continuous when the pitch
   ! rate jumps, unlike q'.
   type RotorState
      real(wp) :: psi = 0, omega = 0, twist = 0, gen_speed = 0, q(nmode,nblade) = 0, v(nmode,nblade) = 0
   end type

   ! Inputs at one instant, their direction or their cotangent. The rates belong to midpoints only.
   ! An aerodynamic model supplies force and torque at a midpoint and receives their cotangents.
   type RotorInput
      real(wp) :: pitch(nblade) = 0, generator = 0, torque(nblade) = 0, force(nmode,nblade) = 0
      real(wp) :: psi = 0, omega = 0
      real(wp) :: pitch_rate(nblade) = 0, accel = 0
   end type
contains
   ! Inputs at a share of the interval from a to b. Values vary linearly, so the rates are constant.
   type(RotorInput) function between(a, b, share, dt) result(u)
      type(RotorInput), intent(in) :: a, b
      real(wp), intent(in) :: share, dt
      u%pitch = (1-share)*a%pitch+share*b%pitch
      u%generator = (1-share)*a%generator+share*b%generator
      u%torque = (1-share)*a%torque+share*b%torque
      u%force = (1-share)*a%force+share*b%force
      u%psi = (1-share)*a%psi+share*b%psi
      u%omega = (1-share)*a%omega+share*b%omega
      u%pitch_rate = (b%pitch-a%pitch)/dt
      u%accel = (b%omega-a%omega)/dt
   end function

   ! Transpose of between.
   subroutine spread(ubar, share, dt, abar, bbar)
      type(RotorInput), intent(in) :: ubar
      real(wp), intent(in) :: share, dt
      type(RotorInput), intent(inout) :: abar, bbar
      call add(abar, 1-share, -1/dt)
      call add(bbar, share, 1/dt)
   contains
      subroutine add(x, part, rate)
         type(RotorInput), intent(inout) :: x
         real(wp), intent(in) :: part, rate
         x%pitch = x%pitch+part*ubar%pitch+rate*ubar%pitch_rate
         x%generator = x%generator+part*ubar%generator
         x%torque = x%torque+part*ubar%torque
         x%force = x%force+part*ubar%force
         x%psi = x%psi+part*ubar%psi
         x%omega = x%omega+part*ubar%omega+rate*ubar%accel
      end subroutine
   end subroutine

   pure function skew(w) result(a)
      real(wp), intent(in) :: w(3)
      real(wp) :: a(3,3)
      a = reshape([0._wp,w(3),-w(2), -w(3),0._wp,w(1), w(2),-w(1),0._wp], [3,3])
   end function

   ! Modal matrix of phi_i . (a phi_j), integrated over the blade mass.
   pure function modal(m, a) result(b)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: a(3,3)
      real(wp) :: b(nmode,nmode)
      integer :: k, l
      b = 0
      do l=1,3
         do k=1,3
            if (a(k,l)/=0) b = b+a(k,l)*m%pair(k,l,:,:)
         end do
      end do
   end function

   ! Turn by the pitch. Positive pitch turns the root axes about -z.
   pure function pitched(beta, x) result(y)
      real(wp), intent(in) :: beta, x(3)
      real(wp) :: y(3)
      y = [cos(beta)*x(1)-sin(beta)*x(2), sin(beta)*x(1)+cos(beta)*x(2), x(3)]
   end function

   ! z cross x, which is the derivative of pitched() with respect to the pitch.
   pure function quarter(x) result(y)
      real(wp), intent(in) :: x(3)
      real(wp) :: y(3)
      y = [-x(2), x(1), 0._wp]
   end function

   ! Gravity in root axes, R(beta) R_cone R(psi) R_tilt [0,0,-g], and its first two derivatives in psi.
   subroutine gravity_axes(m, psi, beta, g, dg, ddg)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: psi, beta
      real(wp), intent(out) :: g(3), dg(3), ddg(3)
      real(wp) :: still(3), along(3), across(3)
      still = sin(m%tilt)*[cos(m%cone), 0._wp, sin(m%cone)]
      along = cos(m%tilt)*[-sin(m%cone), 0._wp, cos(m%cone)]
      across = cos(m%tilt)*[0._wp, 1._wp, 0._wp]
      g = -m%gravity*pitched(beta, still+cos(psi)*along+sin(psi)*across)
      dg = -m%gravity*pitched(beta, cos(psi)*across-sin(psi)*along)
      ddg = m%gravity*pitched(beta, cos(psi)*along+sin(psi)*across)
   end subroutine

   ! Gaussian elimination with partial pivoting for the small systems.
   function solve(matrix, rhs) result(x)
      real(wp), intent(in) :: matrix(:,:), rhs(:)
      real(wp) :: x(size(rhs)), a(size(rhs),size(rhs)+1), row(size(rhs)+1)
      integer :: i, k, p, n
      n = size(rhs)
      a(:,:n) = matrix
      a(:,n+1) = rhs
      do k=1,n
         p = k-1+maxloc(abs(a(k:,k)),1)
         row = a(p,:)
         a(p,:) = a(k,:)
         a(k,:) = row
         do i=k+1,n
            if (a(i,k)/=0) a(i,k:) = a(i,k:)-a(i,k)/a(k,k)*a(k,k:)
         end do
      end do
      do k=n,1,-1
         x(k) = (a(k,n+1)-dot_product(a(k,k+1:n),x(k+1:)))/a(k,k)
      end do
   end function

   real(wp) function blade_change(b, h)
      integer, intent(in) :: b
      real(wp), intent(in) :: h
      blade_change = merge(h, 0._wp, b==1)
   end function

   ! Residual r of blade b and its Jacobian. Rows 1:nmode are the modal equations. Row nmode+1 is the
   ! shaft moment that the blade motion adds to Jr Omega'. p and acc are q' and q''. The prescribed
   ! load and torque enter with coefficient -1 and are left to the caller.
   subroutine blade_terms(m, b, h, psi, omega, accel, beta, rate, q, p, acc, r, jac)
      type(RotorModel), intent(in) :: m
      integer, intent(in) :: b
      real(wp), intent(in) :: h, psi, omega, accel, beta, rate, q(nmode), p(nmode), acc(nmode)
      real(wp), intent(out) :: r(nr), jac(nr,ncol)
      real(wp), dimension(3) :: a, a1, a2, g, dg, ddg, pull
      real(wp), dimension(3,3) :: w, x, y
      real(wp), dimension(nmode,nmode) :: k, c, kin, gyro, lever
      real(wp), dimension(nmode) :: kt_q, kt_p, kw_q
      real(wp) :: flat, change
      a = pitched(beta, [cos(m%cone), 0._wp, sin(m%cone)])
      a1 = quarter(a)
      a2 = quarter(a1)
      flat = cos(m%cone)**2
      change = blade_change(b,h)
      call gravity_axes(m, psi+2*pi*(b-1)/nblade, beta, g, dg, ddg)
      w = skew(omega*a-rate*zhat)
      x = skew(accel*a+omega*rate*a1)+matmul(w,w)
      y = skew(a)
      k = m%k0+change*m%kz+modal(m,x)+omega**2*flat*m%kt+g(3)*m%kw
      c = m%c0+change*m%cz+2*modal(m,w)
      kin = modal(m, matmul(transpose(y),x))
      gyro = modal(m, 2*matmul(transpose(y),w))
      lever = modal(m, transpose(y))
      kt_q = matmul(m%kt,q)
      kt_p = matmul(m%kt,p)
      kw_q = matmul(m%kw,q)
      pull = matmul(m%part,q)

      r(:nmode) = acc+matmul(c,p)+matmul(k,q)+matmul(x(:,3),m%arm)-matmul(g,m%part)
      jac = 0
      jac(:nmode,jq+1:jq+nmode) = k
      jac(:nmode,jp+1:jp+nmode) = c
      jac(:nmode,ja+1:ja+nmode) = identity()
      call moment(matmul(transpose(y),x), 2*matmul(transpose(y),w), transpose(y), r(nr))
      r(nr) = r(nr)-flat*(accel*dot_product(q,kt_q)+2*omega*dot_product(p,kt_q)) &
            - dot_product(dg,pull)+dg(3)/2*dot_product(q,kw_q)
      jac(nr,jq+1:jq+nmode) = edge(matmul(transpose(y),x))+matmul(kin+transpose(kin),q)+matmul(gyro,p) &
         + matmul(lever,acc)-2*flat*(accel*kt_q+omega*kt_p)-matmul(dg,m%part)+dg(3)*kw_q
      jac(nr,jp+1:jp+nmode) = matmul(2*matmul(y(:,3),w),m%arm)+matmul(q,gyro)-2*flat*omega*kt_q
      jac(nr,ja+1:ja+nmode) = matmul(y(:,3),m%arm)+matmul(q,lever)

      jac(:nmode,jpsi) = dg(3)*kw_q-matmul(dg,m%part)
      jac(nr,jpsi) = ddg(3)/2*dot_product(q,kw_q)-dot_product(ddg,pull)
      call along(jomega, a, rate*a1, 0*a)
      jac(:nmode,jomega) = jac(:nmode,jomega)+2*omega*flat*kt_q
      jac(nr,jomega) = jac(nr,jomega)-2*flat*dot_product(p,kt_q)
      call along(jaccel, 0*a, a, 0*a)
      jac(nr,jaccel) = jac(nr,jaccel)-flat*dot_product(q,kt_q)
      call along(jpitch, omega*a1, accel*a1+omega*rate*a2, a1)
      jac(:nmode,jpitch) = jac(:nmode,jpitch)-matmul(quarter(g),m%part)
      jac(nr,jpitch) = jac(nr,jpitch)-dot_product(quarter(dg),pull)
      call along(jrate, -zhat, omega*a1, 0*a)
      jac(:nmode,jh) = blade_change(b,1._wp)*(matmul(m%cz,p)+matmul(m%kz,q))
   contains
      ! Shaft moment of the inertia forces for given products with the lever matrix.
      subroutine moment(yx, yw, yt, value)
         real(wp), intent(in) :: yx(3,3), yw(3,3), yt(3,3)
         real(wp), intent(out) :: value
         value = dot_product(edge(yx),q)+dot_product(q,matmul(modal(m,yx),q)) &
               + dot_product(matmul(yw(3,:),m%arm),p)+dot_product(q,matmul(modal(m,yw),p)) &
               + dot_product(matmul(yt(3,:),m%arm),acc)+dot_product(q,matmul(modal(m,yt),acc))
      end subroutine

      pure function edge(yx) result(e)
         real(wp), intent(in) :: yx(3,3)
         real(wp) :: e(nmode)
         e = matmul(yx(3,:)+yx(:,3),m%arm)
      end function

      ! Derivative along a scalar that changes w, w' and the shaft direction by dw, dt and da.
      subroutine along(col, dw, dt, da)
         integer, intent(in) :: col
         real(wp), intent(in) :: dw(3), dt(3), da(3)
         real(wp), dimension(3,3) :: ww, xx, yy
         ww = skew(dw)
         xx = skew(dt)+matmul(ww,w)+matmul(w,ww)
         yy = transpose(skew(da))
         jac(:nmode,col) = 2*matmul(modal(m,ww),p)+matmul(modal(m,xx),q)+matmul(xx(:,3),m%arm)
         call moment(matmul(yy,x)+matmul(transpose(y),xx), 2*(matmul(yy,w)+matmul(transpose(y),ww)), yy, jac(nr,col))
      end subroutine
   end subroutine

   ! Eliminate the linear shaft equations at the same midpoint as the blades. The columns are
   ! initial twist, initial generator speed, midpoint rotor speed and midpoint generator torque.
   ! Rows give shaft torque, twist rate and generator acceleration. For B = Cs + half*Ks,
   ! Ts = Ks*theta0 + B*(Omega_mid - (omega_g0 + half*(Ts/N - Tg)/Jg)/N).
   pure function shaft_map(m, half) result(a)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half
      real(wp) :: a(3,4), b, ratio
      b = m%shaft_damping+half*m%shaft_stiffness
      ratio = half/(m%generator_inertia*m%gear)
      a(1,:) = [m%shaft_stiffness, -b/m%gear, b, b*ratio]/(1+b*ratio/m%gear)
      a(3,:) = a(1,:)/m%gear
      a(3,4) = a(3,4)-1
      a(3,:) = a(3,:)/m%generator_inertia
      a(2,:) = [0._wp, -1/m%gear, 1._wp, 0._wp]-half*a(3,:)/m%gear
   end function

   ! Implicit midpoint of one structural step of length 2*half with midpoint inputs u. The unknowns
   ! are the midpoint q' of the three blades and Omega'. On return jac holds the blade Jacobians and
   ! left the matrix of the converged step, which the tangent and the adjoint reuse.
   subroutine middle(m, h, half, u, x, shaft, p0, pm, accel, jac, left)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, half
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      real(wp), intent(in) :: shaft(3,4)
      real(wp), intent(out) :: p0(nmode,nblade), pm(nmode,nblade), accel, jac(nr,ncol,nblade), left(ny,ny)
      real(wp) :: change(ny), res(ny), r(nr), psi, omega
      integer :: b, i, trial
      do b=1,nblade
         p0(:,b) = x%v(:,b)+u%pitch_rate(b)*matmul(modal(m,skew(zhat)),x%q(:,b))
      end do
      pm = p0
      accel = merge(u%accel, 0._wp, m%prescribed)
      do trial=1,30
         omega = merge(u%omega, x%omega+half*accel, m%prescribed)
         psi = merge(u%psi, x%psi+half*omega, m%prescribed)
         left = 0
         res(ny) = m%rotor_inertia*accel-sum(u%torque) &
                   +dot_product(shaft(1,:),[x%twist,x%gen_speed,omega,u%generator])
         left(ny,ny) = m%rotor_inertia+half*shaft(1,3)
         do b=1,nblade
            call blade_terms(m, b, h, psi, omega, accel, u%pitch(b), u%pitch_rate(b), &
                             x%q(:,b)+half*pm(:,b), pm(:,b), (pm(:,b)-p0(:,b))/half, r, jac(:,:,b))
            i = nmode*(b-1)
            res(i+1:i+nmode) = r(:nmode)-u%force(:,b)
            res(ny) = res(ny)+r(nr)
            left(i+1:i+nmode,i+1:i+nmode) = to_velocity(jac(:nmode,:,b))
            left(ny:ny,i+1:i+nmode) = to_velocity(jac(nr:nr,:,b))
            left(i+1:i+nmode,ny) = to_accel(jac(:nmode,:,b))
            left(ny:ny,ny) = left(ny:ny,ny)+to_accel(jac(nr:nr,:,b))
         end do
         if (m%prescribed) then
            left(ny,:) = 0
            left(ny,ny) = 1
            res(ny) = 0
         end if
         change = -solve(left, res)
         if (.not.maxval(abs(change))>1.e-12_wp*(1+maxval(abs(pm)))) return
         pm = pm+reshape(change(:ny-1), [nmode,nblade])
         accel = accel+change(ny)
      end do
      pm = ieee_value(1._wp, ieee_quiet_nan)
   contains
      function to_velocity(j) result(a)
         real(wp), intent(in) :: j(:,:)
         real(wp) :: a(size(j,1),nmode)
         a = half*j(:,jq+1:jq+nmode)+j(:,jp+1:jp+nmode)+j(:,ja+1:ja+nmode)/half
      end function

      function to_accel(j) result(a)
         real(wp), intent(in) :: j(:,:)
         real(wp) :: a(size(j,1))
         a = j(:,jaccel)+half*j(:,jomega)+half**2*j(:,jpsi)
      end function
   end subroutine

   ! One structural step from state x. dx carries the direction (dh, du) through the same step.
   subroutine advance(m, h, dh, half, u, du, x, dx)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, dh, half
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(inout) :: x, dx
      real(wp) :: jac(nr,ncol,nblade), left(ny,ny), rhs(ny), z(nmode,nmode), r(nr), d(ncol)
      real(wp), dimension(nmode,nblade) :: p0, pm, dp0, dpm
      real(wp) :: accel, daccel, shaft(3,4)
      integer :: b, i
      z = modal(m,skew(zhat))
      shaft = shaft_map(m,half)
      call middle(m, h, half, u, x, shaft, p0, pm, accel, jac, left)
      rhs(ny) = dot_product(shaft(1,:),[dx%twist,dx%gen_speed,dx%omega,du%generator])-sum(du%torque)
      do b=1,nblade
         dp0(:,b) = dx%v(:,b)+matmul(z, du%pitch_rate(b)*x%q(:,b)+u%pitch_rate(b)*dx%q(:,b))
         d = 0
         d(jq+1:jq+nmode) = dx%q(:,b)
         d(ja+1:ja+nmode) = -dp0(:,b)/half
         d(jpsi) = merge(du%psi, dx%psi+half*dx%omega, m%prescribed)
         d(jomega) = merge(du%omega, dx%omega, m%prescribed)
         d(jpitch) = du%pitch(b)
         d(jrate) = du%pitch_rate(b)
         d(jh) = dh
         r = matmul(jac(:,:,b),d)
         i = nmode*(b-1)
         rhs(i+1:i+nmode) = r(:nmode)-du%force(:,b)
         rhs(ny) = rhs(ny)+r(nr)
      end do
      if (m%prescribed) then
         ! The columns of Omega' in left must not repeat the given Omega and psi.
         call given_rotor(jac, left)
         rhs(ny) = -du%accel
      end if
      rhs = -solve(left, rhs)
      dpm = reshape(rhs(:ny-1), [nmode,nblade])
      daccel = rhs(ny)
      call finish(x, u, 0*x%q, pm, p0, accel)
      call finish(dx, du, x%q, dpm, dp0, daccel)
   contains
      ! moved is the new q of the base state, which only the direction needs.
      subroutine finish(s, input, moved, mid, first, a)
         type(RotorState), intent(inout) :: s
         type(RotorInput), intent(in) :: input
         real(wp), intent(in) :: moved(nmode,nblade), mid(nmode,nblade), first(nmode,nblade), a
         real(wp) :: omega, rates(2)
         integer :: j
         omega = merge(input%omega, s%omega+half*a, m%prescribed)
         rates = matmul(shaft(2:3,:),[s%twist,s%gen_speed,omega,input%generator])
         s%twist = s%twist+2*half*rates(1)
         s%gen_speed = s%gen_speed+2*half*rates(2)
         s%q = s%q+2*half*mid
         do j=1,nblade
            s%v(:,j) = 2*mid(:,j)-first(:,j)-matmul(z, u%pitch_rate(j)*s%q(:,j)+du%pitch_rate(j)*moved(:,j))
         end do
         if (.not.m%prescribed) then
            s%psi = s%psi+2*half*s%omega+2*half**2*a
            s%omega = s%omega+2*half*a
         end if
      end subroutine
   end subroutine

   ! Matrix column of Omega' when Omega and psi do not follow from it.
   subroutine given_rotor(jac, left)
      real(wp), intent(in) :: jac(nr,ncol,nblade)
      real(wp), intent(inout) :: left(ny,ny)
      integer :: b
      do b=1,nblade
         left(nmode*(b-1)+1:nmode*b,ny) = jac(:nmode,jaccel,b)
      end do
   end subroutine

   ! Transpose of advance at its start state x. lambda holds the cotangent of the end state on entry
   ! and of the start state on return. hbar and ubar accumulate.
   subroutine reverse(m, h, half, u, x, lambda, hbar, ubar)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, half
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: ubar
      real(wp) :: jac(nr,ncol,nblade), left(ny,ny), mu(ny), z(nmode,nmode), g(ncol)
      real(wp), dimension(nmode,nblade) :: p0, pm, p0bar
      real(wp) :: accel, end(nmode), shaft(3,4), shaft_bar(4)
      integer :: b, i
      z = modal(m,skew(zhat))
      shaft = shaft_map(m,half)
      call middle(m, h, half, u, x, shaft, p0, pm, accel, jac, left)
      if (m%prescribed) call given_rotor(jac, left)
      do b=1,nblade
         end = x%q(:,b)+2*half*pm(:,b)
         ubar%pitch_rate(b) = ubar%pitch_rate(b)-dot_product(lambda%v(:,b),matmul(z,end))
         lambda%q(:,b) = lambda%q(:,b)-u%pitch_rate(b)*matmul(lambda%v(:,b),z)
         i = nmode*(b-1)
         mu(i+1:i+nmode) = 2*half*lambda%q(:,b)+2*lambda%v(:,b)
      end do
      p0bar = -lambda%v
      shaft_bar = 2*half*matmul([lambda%twist,lambda%gen_speed],shaft(2:3,:))
      mu(ny) = 0
      if (.not.m%prescribed) then
         mu(ny) = 2*half*lambda%omega+2*half**2*lambda%psi+half*shaft_bar(3)
         lambda%omega = lambda%omega+2*half*lambda%psi
      end if
      mu = -solve(transpose(left), mu)
      do b=1,nblade
         i = nmode*(b-1)
         g = matmul(mu(i+1:i+nmode),jac(:nmode,:,b))
         if (.not.m%prescribed) g = g+mu(ny)*jac(nr,:,b)
         ubar%force(:,b) = ubar%force(:,b)-mu(i+1:i+nmode)
         ubar%pitch(b) = ubar%pitch(b)+g(jpitch)
         p0bar(:,b) = p0bar(:,b)-g(ja+1:ja+nmode)/half
         ubar%pitch_rate(b) = ubar%pitch_rate(b)+g(jrate)+dot_product(p0bar(:,b),matmul(z,x%q(:,b)))
         hbar = hbar+g(jh)
         lambda%q(:,b) = lambda%q(:,b)+g(jq+1:jq+nmode)+u%pitch_rate(b)*matmul(p0bar(:,b),z)
         lambda%v(:,b) = p0bar(:,b)
         if (m%prescribed) then
            ubar%psi = ubar%psi+g(jpsi)
            ubar%omega = ubar%omega+g(jomega)
         else
            lambda%psi = lambda%psi+g(jpsi)
            lambda%omega = lambda%omega+half*g(jpsi)+g(jomega)
         end if
      end do
      if (m%prescribed) then
         ubar%accel = ubar%accel-mu(ny)
      else
         ubar%torque = ubar%torque-mu(ny)
         shaft_bar = shaft_bar+mu(ny)*shaft(1,:)
      end if
      lambda%twist = lambda%twist+shaft_bar(1)
      lambda%gen_speed = lambda%gen_speed+shaft_bar(2)
      if (m%prescribed) then
         ubar%omega = ubar%omega+shaft_bar(3)
      else
         lambda%omega = lambda%omega+shaft_bar(3)
      end if
      ubar%generator = ubar%generator+shaft_bar(4)
   end subroutine

   ! One driver interval from row a to row b, in equal structural steps. Without an aerodynamic model
   ! the given loads vary linearly. A prescribed rotor ends at the azimuth and speed of row b.
   subroutine advance_interval(m, h, dh, a, da, b, db, x, dx)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, dh
      type(RotorInput), intent(in) :: a, da, b, db
      type(RotorState), intent(inout) :: x, dx
      real(wp) :: share
      integer :: j
      do j=1,m%substeps
         share = (j-0.5_wp)/m%substeps
         call advance(m, h, dh, m%dt/m%substeps/2, between(a,b,share,m%dt), between(da,db,share,m%dt), x, dx)
      end do
      if (m%prescribed) then
         x%psi = b%psi
         x%omega = b%omega
         dx%psi = db%psi
         dx%omega = db%omega
      end if
   end subroutine

   ! Transpose of advance_interval at its start state x0.
   subroutine reverse_interval(m, h, a, b, x0, lambda, hbar, abar, bbar)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(RotorInput), intent(in) :: a, b
      type(RotorState), intent(in) :: x0
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: abar, bbar
      type(RotorState) :: x(m%substeps), dx
      type(RotorInput) :: ubar
      real(wp) :: half, share
      integer :: j
      half = m%dt/m%substeps/2
      x(1) = x0
      do j=2,m%substeps
         x(j) = x(j-1)
         call advance(m, h, 0._wp, half, between(a,b,(j-1.5_wp)/m%substeps,m%dt), RotorInput(), x(j), dx)
      end do
      if (m%prescribed) then
         bbar%psi = bbar%psi+lambda%psi
         bbar%omega = bbar%omega+lambda%omega
         lambda%psi = 0
         lambda%omega = 0
      end if
      do j=m%substeps,1,-1
         share = (j-0.5_wp)/m%substeps
         ubar = RotorInput()
         call reverse(m, h, half, between(a,b,share,m%dt), x(j), lambda, hbar, ubar)
         call spread(ubar, share, m%dt, abar, bbar)
      end do
   end subroutine

   ! Blades at rest in the turning axes, in equilibrium with weight and centrifugal force at constant
   ! speed and pitch. Aerodynamic loads act from the first step on and do not enter. psi and Omega are
   ! given on entry, and the direction comes from the same equilibrium equation.
   subroutine static_start(m, h, dh, u, du, x, dx)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, dh
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(inout) :: x, dx
      real(wp) :: r(nr), jac(nr,ncol)
      integer :: b
      x%twist = 0
      dx%twist = 0
      x%gen_speed = m%gear*x%omega
      dx%gen_speed = m%gear*dx%omega
      x%v = 0
      dx%v = 0
      do b=1,nblade
         call balance(m, b, h, u, x, r, jac)
         dx%q(:,b) = -solve(jac(:nmode,:nmode), jac(:nmode,jpsi)*dx%psi+jac(:nmode,jomega)*dx%omega &
                            +jac(:nmode,jpitch)*du%pitch(b)+jac(:nmode,jh)*dh)
      end do
   end subroutine

   ! Equilibrium of blade b, with the Jacobian at the solution. The equation is linear in q.
   subroutine balance(m, b, h, u, x, r, jac)
      type(RotorModel), intent(in) :: m
      integer, intent(in) :: b
      real(wp), intent(in) :: h
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(inout) :: x
      real(wp), intent(out) :: r(nr), jac(nr,ncol)
      real(wp), parameter :: rest(nmode) = 0
      call blade_terms(m, b, h, x%psi, x%omega, 0._wp, u%pitch(b), 0._wp, rest, rest, rest, r, jac)
      x%q(:,b) = -solve(jac(:nmode,:nmode), r(:nmode))
      call blade_terms(m, b, h, x%psi, x%omega, 0._wp, u%pitch(b), 0._wp, x%q(:,b), rest, rest, r, jac)
   end subroutine

   ! Transpose of static_start. The blade cotangents move into h, the first pitch, psi and Omega.
   subroutine reverse_start(m, h, u, x, lambda, hbar, ubar)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: ubar
      type(RotorState) :: same
      real(wp) :: r(nr), jac(nr,ncol), g(ncol)
      integer :: b
      same = x
      do b=1,nblade
         call balance(m, b, h, u, same, r, jac)
         g = -matmul(solve(transpose(jac(:nmode,:nmode)),lambda%q(:,b)),jac(:nmode,:))
         lambda%psi = lambda%psi+g(jpsi)
         lambda%omega = lambda%omega+g(jomega)
         ubar%pitch(b) = ubar%pitch(b)+g(jpitch)
         hbar = hbar+g(jh)
      end do
      lambda%omega = lambda%omega+m%gear*lambda%gen_speed
      lambda%twist = 0
      lambda%gen_speed = 0
      lambda%q = 0
      lambda%v = 0
   end subroutine

   subroutine observe_rotor(m, u, du, x, dx, y, dy)
      type(RotorModel), intent(in) :: m
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(in) :: x, dx
      real(wp), intent(out) :: y(:), dy(:)
      real(wp) :: gain
      integer :: i
      gain = m%efficiency/1000
      do i=1,m%ny
         select case (m%kind(i))
         case (out_displacement)
            y(i) = dot_product(m%weight(:,i),x%q(:,m%blade(i)))
            dy(i) = dot_product(m%weight(:,i),dx%q(:,m%blade(i)))
         case (out_velocity)
            y(i) = dot_product(m%weight(:,i),x%v(:,m%blade(i)))
            dy(i) = dot_product(m%weight(:,i),dx%v(:,m%blade(i)))
         case (out_azimuth)
            y(i) = x%psi/degree
            dy(i) = dx%psi/degree
         case (out_speed)
            y(i) = x%omega/rpm
            dy(i) = dx%omega/rpm
         case (out_twist)
            y(i) = x%twist
            dy(i) = dx%twist
         case (out_gen_speed)
            y(i) = x%gen_speed/rpm
            dy(i) = dx%gen_speed/rpm
         case (out_power)
            y(i) = gain*u%generator*x%gen_speed
            dy(i) = gain*(du%generator*x%gen_speed+u%generator*dx%gen_speed)
         end select
      end do
   end subroutine

   subroutine reverse_observe(m, u, x, seed, lambda, ubar)
      type(RotorModel), intent(in) :: m
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      real(wp), intent(in) :: seed(:)
      type(RotorState), intent(inout) :: lambda
      type(RotorInput), intent(inout) :: ubar
      real(wp) :: gain
      integer :: i, b
      gain = m%efficiency/1000
      do i=1,m%ny
         b = m%blade(i)
         select case (m%kind(i))
         case (out_displacement)
            lambda%q(:,b) = lambda%q(:,b)+seed(i)*m%weight(:,i)
         case (out_velocity)
            lambda%v(:,b) = lambda%v(:,b)+seed(i)*m%weight(:,i)
         case (out_azimuth)
            lambda%psi = lambda%psi+seed(i)/degree
         case (out_speed)
            lambda%omega = lambda%omega+seed(i)/rpm
         case (out_twist)
            lambda%twist = lambda%twist+seed(i)
         case (out_gen_speed)
            lambda%gen_speed = lambda%gen_speed+seed(i)/rpm
         case (out_power)
            lambda%gen_speed = lambda%gen_speed+seed(i)*gain*u%generator
            ubar%generator = ubar%generator+seed(i)*gain*x%gen_speed
         end select
      end do
   end subroutine

   pure function identity() result(a)
      real(wp) :: a(nmode,nmode)
      integer :: i
      a = 0
      do i=1,nmode
         a(i,i) = 1
      end do
   end function
end module
